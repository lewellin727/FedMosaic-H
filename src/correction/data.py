from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import heapq
import ijson
import json
import math
from fractions import Fraction
from pathlib import Path
import random
import re

from src.runtime import PROJECT_ROOT


def digest(value):
    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(',', ':'),
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def sample_queries(config):
    cfg = config['correction']['data']
    root = resolve(config['paths']['dataset_dir']) / cfg['split']
    queries, documents, sources = [], {}, {}
    paths = sorted(root.glob('*/*/aug.json'))
    if not paths:
        raise ValueError(f'No training subsets at {root}')
    for path in paths:
        name = str(path.parent.relative_to(root))
        chosen, count = [], 0
        with path.open('rb') as f:
            for i, row in enumerate(ijson.items(f, 'item', use_float=True)):
                q = {
                    'id': f"{name}/{row['qid']}",
                    'qid': row['qid'],
                    'subset': name,
                    'question': row['question'],
                    'answer': row['answer'],
                    'documents': [
                        f"{name}/{passage['id']}"
                        for passage in row['passages']
                    ],
                }
                priority = int(
                    digest(
                        [config['seed'], 'query-order', name, row['qid']]
                    ),
                    16,
                )
                item = (-priority, i, q)
                if len(chosen) < cfg['queries_per_subset']:
                    heapq.heappush(chosen, item)
                elif priority < -chosen[0][0]:
                    heapq.heapreplace(chosen, item)
                count += 1
        if count < cfg['queries_per_subset']:
            raise ValueError(f'{name}: fewer queries than requested')
        selected = [
            q for _, _, q in sorted(chosen, key=lambda item: -item[0])
        ]
        ratio = Fraction(str(cfg['reliability_ratio']))
        for rank, q in enumerate(selected):
            # Fixed positions in the random order; extending the prefix keeps old roles.
            heldout = (
                (rank + 1) * ratio.numerator // ratio.denominator
                > rank * ratio.numerator // ratio.denominator
            )
            q['partition'] = 'reliability' if heldout else 'fit'
        if not any(q['partition'] == 'reliability' for q in selected):
            raise ValueError('Sample too small for the configured held-out ratio')
        wanted = {key for q in selected for key in q['documents']}
        # First augmentation in the entire source, not merely selected queries.
        with path.open('rb') as f:
            for row in ijson.items(f, 'item', use_float=True):
                for a in row['augments']:
                    key = f"{name}/{a['id']}"
                    if key in wanted and key not in documents:
                        documents[key] = {}
        docfile = path.with_name('docs.json')
        with docfile.open('rb') as f:
            for doc in ijson.items(f, 'item', use_float=True):
                key = f"{name}/{doc['id']}"
                if key in wanted:
                    documents[key].update(
                        passage=doc['passage'],
                    )
        queries.extend(selected)
    return {
        'queries': queries,
        'documents': documents,
        'sources': sources,
        'sampling': dict(cfg, seed=config['seed']),
    }


def choose_precisions(count, precisions, same_ratio, rng):
    if count == 1 or rng.random() < same_ratio:
        return [rng.choice(precisions)] * count
    while True:
        result = [rng.choice(precisions) for _ in range(count)]
        if len(set(result)) > 1:
            return result


def balanced_precision_combinations(query, config, phase):
    """Deterministic same/mixed combinations with full per-document coverage."""

    c = config['correction']
    precisions = list(c['precisions'])
    total = c['combinations_per_query']
    document_count = len(query['documents'])
    if document_count == 1:
        same_count = total
    else:
        target = Fraction(str(c['training']['same_precision_ratio'])) * total
        same_count = target.numerator // target.denominator
        remainder = target - same_count
        if remainder and (
            int(digest([config['seed'], phase, query['id'], 'same-count']), 16)
            % remainder.denominator < remainder.numerator
        ):
            same_count += 1
    mixed_count = total - same_count
    rng = random.Random(
        int(digest([config['seed'], phase, query['id'], 'combinations'])[:16], 16)
    )
    order = precisions.copy()
    rng.shuffle(order)
    combinations = [
        {'kind': 'same', 'precisions': [order[i % len(order)]] * document_count}
        for i in range(same_count)
    ]
    for repeat in range(mixed_count):
        bits = [
            order[(position + repeat) % len(order)]
            for position in range(document_count)
        ]
        if len(set(bits)) == 1:
            bits[-1] = order[(repeat + 1) % len(order)]
        combinations.append({'kind': 'mixed', 'precisions': bits})
    rng.shuffle(combinations)
    for index, combination in enumerate(combinations):
        combination['id'] = index
    return combinations


def normalized_weights(scores):
    scores = [float(x) for x in scores]
    if not scores or any(not math.isfinite(x) for x in scores):
        raise ValueError('Expected finite reranking scores')
    scores = [max(0., x) for x in scores]
    total = sum(scores)
    return [x / total for x in scores] if total else [1 / len(scores)] * len(scores)


def preflight_loras(index_file, samples, config, tasks=None):
    """Return every missing/invalid entry; never launch LoRA training."""

    cfg = config['correction']
    path = resolve(index_file)
    index = json.loads(path.read_text())
    entries = index.get('documents', {})
    problems, checked = [], {}
    requested = {}
    default_tasks = [
        {'document': key, 'precision': bits}
        for key in samples['documents']
        for bits in cfg['precisions']
    ]
    for task in tasks if tasks is not None else default_tasks:
        requested.setdefault(task['document'], []).append(task['precision'])
    for key, bits_list in requested.items():
        doc = samples['documents'][key]
        for bits in bits_list:
            label = f'{key}/{bits}'
            try:
                entry = entries[key][str(bits)]
                if entry['epochs'] != cfg['public_lora']['epochs']:
                    raise ValueError('Public LoRA epoch mismatch')
                expected_base = config['quant']['model_paths'][bits]
                if resolve(entry['base_model_path']) != resolve(expected_base):
                    raise ValueError('Training base path mismatch')
                folder = Path(entry['path'])
                folder = folder if folder.is_absolute() else path.parent / folder
                lc = json.loads((folder / 'adapter_config.json').read_text())
                if (
                    lc.get('r') != config['train']['lora_rank']
                    or lc.get('lora_alpha') != config['train']['lora_alpha']
                ):
                    raise ValueError('LoRA rank/alpha mismatch')
                if set(lc['target_modules']) != set(config['train']['target_modules']):
                    raise ValueError('LoRA target modules mismatch')
                unsupported = (
                    'use_dora',
                    'rank_pattern',
                    'alpha_pattern',
                    'modules_to_save',
                    'fan_in_fan_out',
                )
                if lc.get('bias', 'none') != 'none' or any(
                    lc.get(option) for option in unsupported
                ):
                    raise ValueError('Unsupported nonstandard LoRA configuration')
                checked[label] = {
                    'path': str(folder.resolve()),
                    'config': lc,
                }
            except (KeyError, ValueError, OSError) as exc:
                problems.append({'document': key, 'precision': bits, 'error': str(exc)})
    return checked, problems


class AdapterBank:
    def __init__(self, checked, target_layers):
        self.checked, self.target_layers = checked, set(target_layers)

    @lru_cache(maxsize=32)
    def load(self, key, bits):
        from safetensors.torch import load_file
        from src.correction import Adapter

        entry = self.checked[f'{key}/{bits}']
        tensors = load_file(
            str(Path(entry['path']) / 'adapter_model.safetensors'),
            device='cpu',
        )
        if not all(t.isfinite().all() for t in tensors.values()):
            raise ValueError('Public LoRA contains non-finite values')
        factors = {}
        pattern = re.compile(r'^(.*?)\.lora_([AB])(?:\.default)?\.weight$')
        for name, tensor in tensors.items():
            match = pattern.match(name)
            if not match:
                raise ValueError(f'Unsupported adapter tensor: {name}')
            layer = match[1]
            if layer.startswith('base_model.model.'):
                layer = layer[len('base_model.model.') :]
            factors.setdefault(layer, {})[match[2]] = tensor
        if set(factors) != self.target_layers:
            raise ValueError('Adapter layers do not match configured server layers')
        lc = entry['config']
        denominator = math.sqrt(lc['r']) if lc.get('use_rslora') else lc['r']
        scale = lc['lora_alpha'] / denominator
        return {
            name: Adapter(parts['A'], parts['B'], bits, scale)
            for name, parts in factors.items()
        }

    def composition(self, documents, precisions):
        result = {name: [] for name in self.target_layers}
        for key, bits in zip(documents, precisions):
            for name, adapter in self.load(key, bits).items():
                result[name].append(adapter)
        return result


def encode_qa(tokenizer, question, answer, max_length, prompt_template):
    import torch

    prompt = tokenizer.apply_chat_template(
        [
            {
                'role': 'user',
                'content': prompt_template.format(
                    question=question,
                    passages=None,
                ),
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    target = tokenizer.encode(answer, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        target.append(tokenizer.eos_token_id)
    # Do not silently truncate evidence/query or discard answer supervision.
    if not target or len(prompt) + len(target) > max_length:
        raise ValueError('QA exceeds max_length or has no answer tokens')
    ids = prompt + target
    return {
        'input_ids': torch.tensor([ids]),
        'attention_mask': torch.ones(1, len(ids), dtype=torch.long),
        'labels': torch.tensor([[-100] * len(prompt) + target]),
    }


def plan_recipe(config):
    c = config['correction']
    return {
        'version': 3,
        'seed': config['seed'],
        'precisions': c['precisions'],
        'combinations_per_query': c['combinations_per_query'],
        'same_precision_ratio': c['training']['same_precision_ratio'],
    }


def build_composition_plan(samples, config):
    """One compact block per query; epoch ordering remains a trainer concern."""

    recipe = plan_recipe(config)
    queries = {q['id']: q for q in samples['queries']}

    def blocks(partition, phase):
        return [
            {
                'query': q['id'],
                'combinations': balanced_precision_combinations(q, config, phase),
            }
            for q in samples['queries']
            if q['partition'] == partition
        ]

    fit = blocks('fit', 'fit')
    heldout = blocks('reliability', 'heldout')
    tasks = set()
    for block in fit + heldout:
        documents = queries[block['query']]['documents']
        for combination in block['combinations']:
            tasks.update(zip(documents, combination['precisions']))
    return {
        'recipe': recipe,
        'fit': fit,
        'heldout': heldout,
        'tasks': [
            {'document': key, 'precision': bits}
            for key, bits in sorted(tasks)
        ],
    }


def load_preparation(index_file):
    path = resolve(index_file)
    index = json.loads(path.read_text())
    samples_path = path.parent / index['samples_file']
    plan_path = path.parent / index['plan_file']
    samples = json.loads(samples_path.read_text())
    plan = json.loads(plan_path.read_text())
    return samples, plan


def prefetch_batches(batches, load, depth=1):
    """Yield CPU batches in order, keeping at most ``depth`` batches ahead.

    Closing the iterator cancels queued work and joins the single loader thread.
    Exceptions from loading are raised in the consuming training thread.
    """
    if depth == 0:
        for batch in batches:
            yield load(batch)
        return
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='lora-prefetch')
    pending = deque()
    batches = iter(batches)
    try:
        for _ in range(depth + 1):
            batch = next(batches, None)
            if batch is None:
                break
            pending.append(executor.submit(load, batch))
        while pending:
            yield pending.popleft().result()
            batch = next(batches, None)
            if batch is not None:
                pending.append(executor.submit(load, batch))
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
