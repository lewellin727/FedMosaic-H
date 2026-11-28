"""Positive local-utility frequency for corrected B output rows; no optimization."""

from functools import lru_cache
import json
from pathlib import Path

import torch

from .data import AdapterBank, encode_qa, resolve
from .model import CorrectionModel
from .train import save_json


def row_utility(B):
    """Positive values mean increasing this row's current contribution lowers loss."""

    return -(B.grad * B).sum(dim=1).detach()


def empty_counts(model, precisions):
    return {
        name: {
            str(bits): {
                'positive': torch.zeros(
                    layer.base.out_features,
                    dtype=torch.long,
                ),
                'total': torch.zeros(
                    layer.base.out_features,
                    dtype=torch.long,
                ),
            }
            for bits in precisions
        }
        for name, layer in model.layers.items()
    }


def accumulate(counts, model, precisions):
    for name, layer in model.layers.items():
        for bits, B in zip(precisions, layer.correction.captured_factors):
            utility = row_utility(B).cpu()
            if not torch.isfinite(utility).all():
                raise FloatingPointError('Non-finite row utility')
            item = counts[name][str(bits)]
            item['positive'] += (utility > 0).long()
            item['total'] += 1


def summarize(counts, require_coverage=True):
    """Zero utility is nonpositive; unevaluated precision is not zero reliability."""
    output, missing = {}, []
    for name, by_precision in counts.items():
        output[name] = {}
        for bits, item in by_precision.items():
            if (item['total'] == 0).any():
                missing.append(f'{name}/{bits}')
            else:
                output[name][bits] = dict(
                    item,
                    reliability=item['positive'].float() / item['total'],
                )
    if missing and require_coverage:
        raise ValueError(
            'Insufficient precision coverage: ' + ', '.join(missing)
        )
    return output


def build_reliability_tasks(queries, training_config, combinations_per_query,
                            composition_plan=None):
    """Materialize the fixed reliability protocol as indexed independent tasks."""
    if composition_plan is None:
        raise ValueError('Reliability requires the fixed held-out plan')
    planned = {
        block['query']: block['combinations']
        for block in composition_plan['heldout']
    }
    query_ids = {q['id'] for q in queries}
    if set(planned) != query_ids:
        raise ValueError('Reliability plan/query coverage mismatch')
    tasks = []
    for q in queries:
        rows = planned[q['id']]
        if len(rows) != combinations_per_query:
            raise ValueError(
                f"Reliability plan has {len(rows)} combinations for {q['id']}; "
                f'expected {combinations_per_query}'
            )
        for combination in rows:
            tasks.append({
                'index': len(tasks),
                'query': q,
                'repeat': combination['id'],
                'precisions': combination['precisions'],
            })
    expected = len(queries) * combinations_per_query
    if len(tasks) != expected:
        raise ValueError(
            f'Reliability task count mismatch: {len(tasks)} != {expected}'
        )
    return tasks


def partition_reliability_tasks(tasks, shard_index, shard_count):
    """Round-robin partitioning keeps independent shards balanced and deterministic."""
    if (
        not isinstance(shard_index, int)
        or not isinstance(shard_count, int)
        or shard_count <= 0
        or shard_index < 0
        or shard_index >= shard_count
    ):
        raise ValueError('Invalid reliability shard index/count')
    return tasks[shard_index::shard_count]


def merge_counts(parts):
    """Sum raw counts across shards; ratios are computed only after summation."""
    if not parts:
        raise ValueError('No reliability count shards')
    first = parts[0]
    merged = {}
    for name, by_precision in first.items():
        merged[name] = {}
        for bits, item in by_precision.items():
            positive = item['positive'].clone().long()
            total = item['total'].clone().long()
            for part in parts[1:]:
                if set(part) != set(first):
                    raise ValueError('Reliability shard layer coverage mismatch')
                other = part[name].get(bits)
                if other is None or other['positive'].shape != positive.shape:
                    raise ValueError('Reliability shard precision/shape mismatch')
                positive += other['positive'].to(dtype=torch.long)
                total += other['total'].to(dtype=torch.long)
            merged[name][bits] = {'positive': positive, 'total': total}
    return merged


def estimate(model, tokenizer, queries, weights, bank, training_config,
             combinations_per_query, prompt_template, output_dir=None,
             composition_plan=None, tasks=None, require_coverage=True,
             progress_file=None):
    """Reuse held-out QA and the training composition distribution.

    Parameter values remain fixed. Temporary B_hat leaves are created on each
    forward; flags are restored on exit, and no mask parameterization is changed.
    """
    cfg = training_config['correction']
    counts = empty_counts(model, cfg['precisions'])
    if tasks is None:
        tasks = build_reliability_tasks(
            queries,
            training_config,
            combinations_per_query,
            composition_plan=composition_plan,
        )

    def write_progress(status, completed):
        if progress_file is None:
            return
        path = Path(progress_file)
        record = {}
        if path.exists():
            try:
                record = json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        record.update(status=status, completed=completed, total=len(tasks))
        save_json(path, record)

    write_progress("running", 0)
    parameters = list(model.parameters())
    original_flags = [p.requires_grad for p in parameters]
    training_modes = {module: module.training for module in model.modules()}
    model.requires_grad_(False)
    model.eval()
    model.capture_reliability(True)
    device = next(model.parameters()).device
    observation_file = None
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        observation_file = (output_dir / 'observations.jsonl').open('a')
    try:
        for position, task in enumerate(tasks, 1):
            q = task['query']
            bits = task['precisions']
            model.set_adapters(
                bank.composition(q['documents'], bits),
                weights[q['id']],
            )
            inputs = encode_qa(
                tokenizer,
                q['question'],
                q['answer'],
                cfg['training']['max_length'],
                prompt_template,
            )
            loss = model(
                **{key: value.to(device) for key, value in inputs.items()}
            ).loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite reliability QA loss')
            loss.backward()  # QA only; no U/V regularizer and no optimizer step.
            accumulate(counts, model, bits)
            model.clear_adapters()
            if observation_file:
                observation_file.write(
                    json.dumps(
                        {
                            'task_index': task['index'],
                            'query': q['id'],
                            'repeat': task['repeat'],
                            'precisions': bits,
                            'qa_loss': loss.item(),
                        }
                    )
                    + '\n'
                )
                observation_file.flush()
            if progress_file and (position == len(tasks) or position % 100 == 0):
                write_progress("running", position)
            if position == len(tasks) or position % 100 == 0:
                print(
                    f"Reliability tasks {position}/{len(tasks)} completed",
                    flush=True,
                )
        write_progress("completed", len(tasks))
        if output_dir:
            torch.save(counts, Path(output_dir) / 'counts.pt')
        return summarize(counts, require_coverage=require_coverage)
    finally:
        if observation_file:
            observation_file.close()
        model.clear_adapters()
        model.capture_reliability(False)
        for parameter, flag in zip(parameters, original_flags):
            parameter.requires_grad_(flag)
        for module, mode in training_modes.items():
            module.training = mode


def load_reliability_context(config):
    cfg = config['correction']['reliability']
    repeats = config['correction']['combinations_per_query']
    if cfg['checkpoint'] is None:
        raise ValueError('Set reliability.checkpoint')
    checkpoint = resolve(cfg['checkpoint'])
    source = checkpoint.parent
    # Read only trusted local checkpoints produced by correction training.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    contract = json.loads((source / 'training_contract.json').read_text())
    if state.get('contract') != contract:
        raise ValueError('Checkpoint/training contract mismatch')
    samples = json.loads((source / 'samples.json').read_text())
    checked = json.loads((source / 'adapter_manifest.json').read_text())
    weight_record = json.loads((source / 'weights.json').read_text())
    plan = json.loads((source / 'composition_plan.json').read_text())
    if (
        repeats != plan['recipe']['combinations_per_query']
    ):
        raise ValueError('Reliability combination plan changed; extend preparation first')
    c = contract['correction']
    if state['epoch'] < c['training']['epochs']:
        run = json.loads((source / 'run.json').read_text())
        if run['status'] != 'completed':
            raise ValueError('Finish U/V training before reliability estimation')
    queries = [q for q in samples['queries'] if q['partition'] == 'reliability']
    tasks = build_reliability_tasks(
        queries,
        {'seed': contract['seed'], 'correction': c},
        repeats,
        composition_plan=plan,
    )
    if len(tasks) != len(queries) * repeats:
        raise ValueError('Reliability plan does not cover all held-out queries')
    missing = [
        task for task in plan['tasks']
        if f"{task['document']}/{task['precision']}" not in checked
    ]
    if missing:
        raise ValueError(
            f'{len(missing)} reliability/training LoRAs missing from adapter manifest'
        )
    if set(weight_record['weights']) < {q['id'] for q in queries}:
        raise ValueError('Reranking cache does not cover reliability queries')
    return {
        'cfg': cfg,
        'repeats': repeats,
        'checkpoint': checkpoint,
        'source': source,
        'state': state,
        'contract': contract,
        'samples': samples,
        'checked': checked,
        'weight_record': weight_record,
        'plan': plan,
        'queries': queries,
        'tasks': tasks,
        'correction': c,
    }


def load_reliability_model(context, device_index=0):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils import USER_PROMPT_LORA

    contract = context['contract']
    c = context['correction']
    torch.manual_seed(contract['seed'])
    base_path = contract['server']
    base = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.float32,
        device_map={'': int(device_index)},
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = CorrectionModel(
        base,
        list(context['state']['uv']),
        c['precisions'],
        c['p'],
        c['v_init_std'],
    )
    for name, layer in model.layers.items():
        layer.correction.load_state_dict(context['state']['uv'][name])
    return model, tokenizer, USER_PROMPT_LORA


def run_reliability_shard(config, output_dir, shard_index, shard_count,
                          max_tasks=None):
    """Run one independent reliability shard; the controller merges raw counts."""
    context = load_reliability_context(config)
    tasks = context['tasks']
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    shard_tasks = partition_reliability_tasks(tasks, shard_index, shard_count)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_json(
        output / 'worker.json',
        {
            'status': 'running',
            'shard_index': shard_index,
            'shard_count': shard_count,
            'tasks': len(shard_tasks),
            'completed': 0,
            'task_indices': [task['index'] for task in shard_tasks],
        },
    )
    try:
        model, tokenizer, prompt_template = load_reliability_model(context)
        result = estimate(
            model,
            tokenizer,
            context['queries'],
            context['weight_record']['weights'],
            AdapterBank(context['checked'], list(context['state']['uv'])),
            {'seed': context['contract']['seed'], 'correction': context['correction']},
            context['repeats'],
            prompt_template,
            output,
            composition_plan=context['plan'],
            tasks=shard_tasks,
            require_coverage=False,
            progress_file=output / 'worker.json',
        )
        torch.save(result, output / 'reliability.pt')
        save_json(output / 'worker.json', {
            'status': 'completed',
            'shard_index': shard_index,
            'shard_count': shard_count,
            'tasks': len(shard_tasks),
            'completed': len(shard_tasks),
            'task_indices': [task['index'] for task in shard_tasks],
        })
    except BaseException as exc:
        save_json(output / 'worker.json', {
            'status': 'failed',
            'shard_index': shard_index,
            'shard_count': shard_count,
            'tasks': len(shard_tasks),
            'task_indices': [task['index'] for task in shard_tasks],
            'error': str(exc),
        })
        raise


def run_reliability(config, args):
    context = load_reliability_context(config)
    cfg = context['cfg']
    repeats = context['repeats']
    checkpoint = context['checkpoint']
    source = context['source']
    state = context['state']
    contract = context['contract']
    samples = context['samples']
    checked = context['checked']
    weight_record = context['weight_record']
    plan = context['plan']
    queries = context['queries']
    c = context['correction']
    base_path = contract['server']
    output = (
        resolve(config['correction']['save_dir'])
        / 'runs'
        / config['run_id']
        / 'reliability'
    )
    output.mkdir(parents=True, exist_ok=False)
    info = {
        'status': 'running',
        'checkpoint': str(checkpoint),
        'training_contract': state['contract'],
        'heldout_queries': len(queries),
        'combinations_per_query': repeats,
        'precisions': c['precisions'],
        'seed': contract['seed'],
        'sampling': 'same fixed held-out combinations used for early stopping',
    }
    save_json(output / 'run.json', info)
    try:
        model, tokenizer, prompt_template = load_reliability_model(context)
        result = estimate(
            model,
            tokenizer,
            queries,
            weight_record['weights'],
            AdapterBank(checked, list(state['uv'])),
            {'seed': contract['seed'], 'correction': c},
            repeats,
            prompt_template,
            output,
            composition_plan=plan,
        )
        torch.save(result, output / 'reliability.pt')
        save_json(
            output / 'summary.json',
            {
                name: {
                    bits: {
                        'rows': len(item['reliability']),
                        'observations_per_row': int(item['total'][0]),
                        'mean_reliability': float(
                            item['reliability'].mean()
                        ),
                    }
                    for bits, item in values.items()
                }
                for name, values in result.items()
            },
        )
        info['status'] = 'completed'
        config['outputs'] = {'reliability': str(output / 'reliability.pt')}
    except BaseException as exc:
        info.update(status='failed', error=str(exc))
        raise
    finally:
        save_json(output/'run.json', info)


@lru_cache(maxsize=1)
def _load_row_reliability(path):
    """Cache the trusted CPU artifact once per process; callers keep it frozen."""
    return torch.load(path, map_location='cpu', weights_only=True)


def load_mask_reliability(path, source_bits):
    """Select the actual LoRA source precision, retaining canonical layer names."""
    if source_bits is None:
        raise ValueError('Mask reliability requires explicit LoRA source_bits')
    rows = _load_row_reliability(str(resolve(path)))
    bits = str(source_bits)
    selected = {}
    for name, precisions in rows.items():
        if bits not in precisions:
            raise ValueError(f'Missing {bits}-bit reliability for {name}')
        row = precisions[bits]['reliability'].detach().float()
        if row.ndim != 1 or not torch.isfinite(row).all() or ((row < 0) | (row > 1)).any():
            raise ValueError(f'Invalid row reliability for {name}/{bits}')
        selected[name] = row
    return selected


def reliability_weights(scores, masks, source_bits, reliability):
    """Row-weighted document reliability and normalized relevance x reliability."""
    if not (len(scores) == len(masks) == len(source_bits)):
        raise ValueError('Scores, masks and source precisions must align')
    scores = torch.as_tensor(scores, dtype=torch.float64)
    if not torch.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Relevance scores must be finite and nonnegative')
    if not scores.numel():
        return [], []
    rhos = []
    for mask, bits in zip(masks, source_bits):
        rows = reliability[bits]
        if set(mask) != set(rows):
            raise ValueError('Mask and reliability target layers differ')
        count, weighted = 0.0, 0.0
        for name, value in mask.items():
            m = value.detach().cpu().reshape(-1).double()
            r = rows[name].detach().cpu().reshape(-1).double()
            if m.shape != r.shape:
                raise ValueError(f'Mask/reliability row mismatch: {name}')
            count += m.sum().item()
            weighted += (m * r).sum().item()
        rhos.append(weighted / count if count else 0.0)
    products = scores * torch.tensor(rhos, dtype=torch.float64)
    if products.sum() > 0:
        weights = products / products.sum()
    elif scores.sum() > 0:
        weights = scores / scores.sum()
    else:
        weights = torch.ones_like(scores) / scores.numel()
    return weights.tolist(), rhos
