"""U/V-only QA training. Public LoRA training is deliberately not automatic."""

from contextlib import nullcontext
import json
import math
import os
import time
from pathlib import Path
import random

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .data import (
    AdapterBank,
    digest,
    encode_qa,
    load_preparation,
    normalized_weights,
    plan_recipe,
    preflight_loras,
    resolve,
)
from .model import CorrectionModel


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    )
    temporary.replace(path)


def validate_config(config):
    c = config['correction']
    t = c['training']
    missing = []
    required = [
        (c, ['p', 'v_init_std', 'combinations_per_query']),
        (c['data'], ['reliability_ratio']),
        (c['public_lora'], ['epochs', 'index_file', 'adapter_dir']),
        (
            t,
            [
                'epochs',
                'learning_rate',
                'batch_size',
                'gradient_accumulation_steps',
                'regularization',
                'same_precision_ratio',
                'optimizer',
                'max_length',
                'checkpoint_every_steps',
            ],
        ),
    ]
    for section, keys in required:
        missing.extend(key for key in keys if section.get(key) is None)
    if missing:
        raise ValueError(
            'Resolve TODO discuss parameters before training: '
            + ', '.join(missing)
        )
    prefetch = t.get('prefetch_batches', 0)
    if not isinstance(prefetch, int) or isinstance(prefetch, bool) or prefetch < 0:
        raise ValueError('prefetch_batches must be a nonnegative integer')
    integer_values = [
        ('seed', config['seed']),
        ('p', c['p']),
        ('combinations_per_query', c['combinations_per_query']),
        ('queries_per_subset', c['data']['queries_per_subset']),
        ('public_lora.epochs', c['public_lora']['epochs']),
    ] + [
        (key, t[key])
        for key in [
            'epochs',
            'batch_size',
            'gradient_accumulation_steps',
            'max_length',
            'checkpoint_every_steps',
        ]
    ]
    for name, value in integer_values:
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < (0 if name == 'seed' else 1)
        ):
            raise ValueError(f'Invalid integer {name}')
    for key, value in [
        ('v_init_std', c['v_init_std']),
        ('learning_rate', t['learning_rate']),
    ]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(key + ' must be positive')
    if not math.isfinite(t['regularization']) or t['regularization'] < 0:
        raise ValueError('Invalid regularization')
    if not (
        0 < c['data']['reliability_ratio'] < 1
        and 0 <= t['same_precision_ratio'] <= 1
    ):
        raise ValueError('Invalid sampling ratio')
    if not (
        t.get('lr_schedule', 'constant') in ['constant', 'linear', 'constant_with_warmup']
        and 0 <= t.get('warmup_ratio', 0) < 1
    ):
        raise ValueError('Invalid learning-rate schedule or warmup ratio')
    if 'warmup_steps' in t and (not isinstance(t['warmup_steps'], int) or t['warmup_steps'] < 0):
        raise ValueError('warmup_steps must be nonnegative')
    early = t.get('early_stopping')
    if early and (not isinstance(early['patience'], int) or early['patience'] < 1
                  or not math.isfinite(early['min_delta']) or early['min_delta'] < 0):
        raise ValueError('Invalid early-stopping patience or min_delta')
    if c['data']['split'] != 'train':
        raise ValueError('Correction uses train only')
    if t['optimizer'] not in ('adam', 'adamw'):
        raise ValueError('Supported optimizers: adam, adamw')
    if len(set(c['precisions'])) < 2 or len(c['precisions']) != len(set(c['precisions'])):
        raise ValueError('Need distinct precisions for mixed sampling')


class TrainingObjective(torch.nn.Module):
    """Put QA and L2 in the DDP graph, including unused precision parameters."""
    def __init__(self, model, regularization):
        super().__init__()
        self.model = model
        self.regularization = regularization

    def forward(self, **inputs):
        qa = self.model(**inputs).loss
        regularizer = self.regularization * sum(
            p.square().sum() for p in self.model.parameters() if p.requires_grad
        )
        return qa, regularizer


def distributed_context():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def local_offsets(size, rank, world_size):
    """No padding or duplicate samples; caller handles an empty rank with zero loss."""
    return list(range(rank, size, world_size))


class Trainer:
    """One composition per forward; logical batches accumulate independent QA losses.

    Checkpoints are saved only at optimizer-step boundaries, including an epoch's
    final partial batch. Resume stores epoch order and RNG states exactly.
    """
    def __init__(self, model, tokenizer, queries, weights, bank, config, output,
                 contract, prompt_template, validation_queries=None,
                 composition_plan=None, distributed=True):
        self.model, self.tokenizer, self.queries = model, tokenizer, queries
        self.weights, self.bank, self.config = weights, bank, config
        self.output = Path(output)
        self.contract = contract
        self.prompt_template = prompt_template
        self.output.mkdir(parents=True, exist_ok=True)
        self.settings = config['correction']['training']
        self.validation_queries = validation_queries or []
        if composition_plan is None:
            raise ValueError('Correction training requires a fixed composition plan')
        self.composition_plan = composition_plan
        self.fit_combinations = {
            block['query']: block['combinations']
            for block in composition_plan['fit']
        }
        heldout = {
            block['query']: block['combinations']
            for block in composition_plan['heldout']
        }
        validation_by_id = {q['id']: q for q in self.validation_queries}
        if set(self.fit_combinations) != {q['id'] for q in self.queries}:
            raise ValueError('Fit plan/query coverage mismatch')
        if set(heldout) != set(validation_by_id):
            raise ValueError('Held-out plan/query coverage mismatch')
        self.validation_tasks = [
            (validation_by_id[query], combination)
            for query, combinations in heldout.items()
            for combination in combinations
        ]
        self.validation_results = {}
        self.early_stop = {'best_loss': None, 'best_epoch': None, 'reference_loss': None,
                           'bad_epochs': 0, 'last_epoch': -1, 'stopped': False}
        self.epoch_totals = [0.0, 0.0, 0]
        self.training_results = {}
        self.rank, self.world_size = distributed_context() if distributed else (0, 1)
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.forward_model = TrainingObjective(model, self.settings['regularization'])
        if self.world_size > 1:
            device = next(model.parameters()).device
            self.forward_model = DistributedDataParallel(
                self.forward_model,
                device_ids=[device.index] if device.type == 'cuda' else None,
                broadcast_buffers=False,
            )
        cls = {
            'adam': torch.optim.Adam,
            'adamw': torch.optim.AdamW,
        }[self.settings['optimizer']]
        # L2 is explicitly included in the objective; disable optimizer weight decay.
        self.optimizer = cls(
            self.parameters,
            lr=self.settings['learning_rate'],
            weight_decay=0,
        )
        batch = (
            self.settings['batch_size']
            * self.settings['gradient_accumulation_steps']
        )
        self.total_steps = (
            math.ceil(len(queries) / batch)
            * config['correction']['combinations_per_query']
            * self.settings['epochs']
        )
        self.warmup_steps = self.settings.get('warmup_steps', math.ceil(
            self.total_steps * self.settings.get('warmup_ratio', 0)
        ))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self.lr_factor)
        self.rng = random.Random(
            int(digest([config['seed'], 'correction-training'])[:16], 16)
        )
        self.epoch, self.position, self.combination = 0, 0, 0
        self.step, self.order = 0, None

    def lr_factor(self, step):
        if self.settings.get('lr_schedule', 'constant') == 'constant':
            return 1.
        if step < self.warmup_steps:
            return step / max(1, self.warmup_steps)
        if self.settings.get('lr_schedule') == 'constant_with_warmup':
            return 1.0
        return max(
            0.0,
            (self.total_steps - step)
            / max(1, self.total_steps - self.warmup_steps),
        )

    def evaluate(self):
        """Average QA loss over every fixed held-out combination."""
        if not self.validation_tasks:
            return
        device = next(self.model.parameters()).device
        self.model.eval()
        total = 0.0
        try:
            with torch.no_grad():
                for q, combination in self.validation_tasks[
                    self.rank::self.world_size
                ]:
                    bits = combination['precisions']
                    self.model.set_adapters(
                        self.bank.composition(q['documents'], bits),
                        self.weights[q['id']],
                    )
                    inputs = encode_qa(
                        self.tokenizer,
                        q['question'],
                        q['answer'],
                        self.settings['max_length'],
                        self.prompt_template,
                    )
                    loss = self.model(
                        **{key: value.to(device) for key, value in inputs.items()}
                    ).loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite held-out QA loss')
                    total += loss.item()
        finally:
            self.model.clear_adapters()
        if self.world_size > 1:
            total_tensor = torch.tensor(total, dtype=torch.float64, device=device)
            dist.all_reduce(total_tensor)
            total = total_tensor.item()
        result = {
            'epoch': self.epoch,
            'queries': len(self.validation_queries),
            'combinations': len(self.validation_tasks),
            'qa_loss': total / len(self.validation_tasks),
        }
        result.update(self.training_results.get(str(self.epoch), {}))
        self.validation_results[str(self.epoch)] = result
        if self.rank == 0:
            save_json(self.output / 'validation.json', self.validation_results)
            print('Held-out', json.dumps(result), flush=True)

    def update_early_stopping(self):
        """Best checkpoint follows any decrease; patience uses significant decreases."""
        cfg = self.settings.get('early_stopping')
        if not cfg or self.early_stop['last_epoch'] == self.epoch:
            return
        value = self.validation_results[str(self.epoch)]['qa_loss']
        state = self.early_stop
        improved = state['best_loss'] is None or value < state['best_loss']
        if improved:
            state.update(best_loss=value, best_epoch=self.epoch)
        if state['reference_loss'] is None or value <= state['reference_loss'] - cfg['min_delta']:
            state.update(reference_loss=value, bad_epochs=0)
        else:
            state['bad_epochs'] += 1
        state.update(last_epoch=self.epoch, stopped=state['bad_epochs'] >= cfg['patience'])
        self.validation_results[str(self.epoch)].update(
            best_epoch=state['best_epoch'], best_validation_loss=state['best_loss'],
            bad_epochs=state['bad_epochs'], early_stopped=state['stopped'])
        if self.rank == 0:
            save_json(self.output / 'validation.json', self.validation_results)
            print('Early stopping', json.dumps(state), flush=True)
        if improved:
            self.checkpoint('best_checkpoint.pt')

    def checkpoint(self, name='checkpoint.pt'):
        if self.world_size > 1:
            local_rng = {'python': self.rng.getstate(), 'torch': torch.get_rng_state(),
                         'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None}
            rank_rng = [None] * self.world_size
            dist.all_gather_object(rank_rng, local_rng)
            if self.rank != 0:
                dist.barrier()
                return
        state = {
            'contract': self.contract,
            'uv': {
                name: layer.correction.state_dict()
                for name, layer in self.model.layers.items()
            },
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'validation': self.validation_results,
            'early_stop': self.early_stop,
            'epoch_totals': self.epoch_totals,
            'training_results': self.training_results,
            'epoch': self.epoch,
            'position': self.position,
            'combination': self.combination,
            'step': self.step,
            'order': self.order,
            'rng': self.rng.getstate(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_initialized() and self.world_size == 1
                else None
            ),
        }
        if self.world_size > 1:
            state['rank_rng'] = rank_rng
            state['world_size'] = self.world_size
        temp = self.output / (name + '.tmp')
        torch.save(state, temp)
        temp.replace(self.output / name)
        if self.world_size > 1:
            dist.barrier()

    def restore(self, path):
        # Checkpoints are trusted local training artifacts, not arbitrary uploads.
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state['contract'] != self.contract:
            raise ValueError('Checkpoint input/config fingerprint mismatch')
        for name, layer in self.model.layers.items():
            layer.correction.load_state_dict(state['uv'][name])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.validation_results = state['validation']
        self.early_stop = state.get('early_stop', self.early_stop)
        self.epoch_totals = state.get('epoch_totals', [0.0, 0.0, 0])
        self.training_results = state.get('training_results', {})
        if self.validation_queries and self.rank == 0:
            save_json(self.output / 'validation.json', self.validation_results)
        self.epoch, self.position, self.step, self.order = (
            state[key] for key in ['epoch', 'position', 'step', 'order']
        )
        self.combination = state.get('combination', 0)
        self.rng.setstate(state['rng'])
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if 'rank_rng' in state:
            if state['world_size'] != self.world_size:
                raise ValueError('Resume requires the original DDP world size')
            rng = state['rank_rng'][self.rank]
            self.rng.setstate(rng['python'])
            torch.set_rng_state(rng['torch'])
            if rng['cuda'] is not None:
                torch.cuda.set_rng_state(rng['cuda'])
        self.model.clear_adapters()
        metrics = self.output / 'metrics.jsonl'
        if metrics.exists() and self.rank == 0:
            committed = []
            for line in metrics.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # interrupted final log write
                if row['step'] <= self.step:
                    committed.append(line)
            temp = metrics.with_suffix('.jsonl.tmp')
            temp.write_text(
                '\n'.join(committed) + ('\n' if committed else '')
            )
            temp.replace(metrics)

    def run(self, max_steps=None):
        if not self.queries:
            raise ValueError('No fit queries')
        if self.settings.get('early_stopping') and not self.validation_tasks:
            raise ValueError('Early stopping requires held-out combinations')
        if self.early_stop['stopped']:
            return
        settings = self.settings
        logical_batch = (
            settings['batch_size'] * settings['gradient_accumulation_steps']
        )
        combinations_per_query = self.config['correction']['combinations_per_query']
        device = next(self.model.parameters()).device
        self.model.eval()
        if self.step == 0 and '0' not in self.validation_results:
            self.evaluate()
            self.update_early_stopping()
        while self.epoch < settings['epochs']:
            if self.order is None:
                self.order = list(range(len(self.queries)))
                self.rng.shuffle(self.order)
            step_started = time.perf_counter()
            group = self.order[self.position:self.position + logical_batch]
            combination_index = self.combination
            self.optimizer.zero_grad(set_to_none=True)
            qa_total = 0.0
            regularizer_total = 0.0
            compositions = []
            offsets = local_offsets(len(group), self.rank, self.world_size)
            active = bool(offsets)
            for local_index, offset in enumerate(offsets or [0]):
                index = group[offset]
                q = self.queries[index]
                combination = self.fit_combinations[q['id']][combination_index]
                bits = combination['precisions']
                self.model.set_adapters(
                    self.bank.composition(q['documents'], bits),
                    self.weights[q['id']],
                )
                inputs = encode_qa(
                    self.tokenizer,
                    q['question'],
                    q['answer'],
                    settings['max_length'],
                    self.prompt_template,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                sync = (
                    self.forward_model.no_sync()
                    if self.world_size > 1 and local_index + 1 < len(offsets)
                    else nullcontext()
                )
                with sync:
                    qa, regularizer = self.forward_model(**inputs)
                    loss = qa + regularizer
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite QA/correction loss')
                    scale = self.world_size / len(group) if active else 0.0
                    (loss * scale).backward()
                if active:
                    qa_total += qa.detach().item()
                    regularizer_total += regularizer.detach().item()
                self.model.clear_adapters()
            if any(
                parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
                for parameter in self.parameters
            ):
                raise FloatingPointError('Non-finite U/V gradient')
            if self.world_size > 1:
                totals = torch.tensor(
                    [qa_total, regularizer_total],
                    dtype=torch.float64,
                    device=device,
                )
                dist.all_reduce(totals)
                qa_total, regularizer_total = totals.tolist()
            for index in group:
                q = self.queries[index]
                combination = self.fit_combinations[q['id']][combination_index]
                compositions.append({
                    'query': q['id'],
                    'combination': combination['id'],
                    'kind': combination['kind'],
                    'precisions': combination['precisions'],
                })
            learning_rate = self.optimizer.param_groups[0]['lr']
            self.optimizer.step()
            self.scheduler.step()
            self.step += 1
            self.epoch_totals[0] += qa_total
            self.epoch_totals[1] += regularizer_total
            self.epoch_totals[2] += len(group)
            self.combination += 1
            if self.combination == combinations_per_query:
                self.combination = 0
                self.position += len(group)
            if self.position == len(self.order):
                self.epoch += 1
                self.training_results[str(self.epoch)] = {
                    'train_qa_loss': self.epoch_totals[0] / self.epoch_totals[2],
                    'train_regularizer': self.epoch_totals[1] / self.epoch_totals[2],
                    'train_combinations': self.epoch_totals[2],
                }
                self.epoch_totals = [0.0, 0.0, 0]
                self.position = 0
                self.combination = 0
                self.order = None
            row = {
                'step': self.step,
                'step_seconds': time.perf_counter() - step_started,
                'completed_epochs': self.epoch,
                'position': self.position,
                'next_combination': self.combination,
                'learning_rate': learning_rate,
                'qa_loss': qa_total / len(group),
                'regularizer': regularizer_total / len(group),
                'compositions': compositions,
            }
            if self.rank == 0:
                with (self.output / 'metrics.jsonl').open('a') as metrics_file:
                    metrics_file.write(json.dumps(row) + '\n')
                print(json.dumps({
                    key: value for key, value in row.items()
                    if key != 'compositions'
                }), flush=True)
            if self.order is None:
                self.evaluate()
                self.update_early_stopping()
            if self.order is None or self.step % settings['checkpoint_every_steps'] == 0:
                self.checkpoint()
            if self.early_stop['stopped']:
                return
            if max_steps is not None and self.step >= max_steps:
                self.checkpoint()
                return
        self.checkpoint()


def prepare_training(config, args, output):
    """Rank-zero input verification and reranker cache, shared by all workers."""
    c = config['correction']
    resume = getattr(args, 'resume', None)
    if resume:
        samples = json.loads((output / 'samples.json').read_text())
        plan = json.loads(
            (output / 'composition_plan.json').read_text()
        )
    else:
        index = resolve(c['public_lora']['index_file'])
        if not index.is_file():
            save_json(
                output / 'missing_loras.json',
                [
                    {
                        'error': (
                            'Public LoRA index missing; '
                            'run correction_prepare_lora first'
                        )
                    }
                ],
            )
            raise ValueError('Missing public LoRA index; run preparation first')
        samples, plan = load_preparation(index)
        save_json(output / 'samples.json', samples)
        save_json(output / 'composition_plan.json', plan)
    if plan['recipe'] != plan_recipe(config):
        raise ValueError('Combination recipe changed; extend preparation before training')
    index = resolve(c['public_lora']['index_file'])
    if not index.is_file():
        missing = [
            dict(task, error='LoRA index file missing')
            for task in plan['tasks']
        ]
        save_json(output / 'missing_loras.json', missing)
        raise ValueError(
            'Missing public LoRA index; '
            f'{len(missing)} required adapters listed in '
            f'{output}/missing_loras.json'
        )
    checked, missing = preflight_loras(
        index,
        samples,
        config,
        tasks=plan['tasks'],
    )
    save_json(output / 'missing_loras.json', missing)
    if missing:
        raise ValueError(
            f'{len(missing)} missing/invalid public LoRAs; '
            'see missing_loras.json'
        )
    adapter_manifest = output / 'adapter_manifest.json'
    if not resume:
        save_json(adapter_manifest, checked)
    weights_path = output / 'weights.json'
    weight_contract = {
        'model_path': config['rank']['rank_model_path'],
    }
    cache = c['training'].get('weights_cache')
    weights_source = weights_path if weights_path.exists() or not cache else resolve(cache)
    if weights_source.exists():
        weight_record = json.loads(weights_source.read_text())
        if (
            weight_record['contract'].get('model_path')
            != weight_contract['model_path']
        ):
            raise ValueError('Reranking cache mismatch')
        if set(weight_record['weights']) != {q['id'] for q in samples['queries']}:
            raise ValueError('Reranking cache query coverage mismatch')
        if weights_source != weights_path:
            save_json(weights_path, weight_record)
    else:
        from FlagEmbedding import FlagReranker
        ranker = FlagReranker(
            config['rank']['rank_model_path'],
            use_fp16=True,
            devices='cuda:0',
        )
        values = {}
        for query_index, q in enumerate(samples['queries'], 1):
            scores = ranker.compute_score(
                [
                    (
                        q['question'],
                        samples['documents'][key]['passage'],
                    )
                    for key in q['documents']
                ],
                normalize=True,
            )
            if isinstance(scores, (int, float)):
                scores = [scores]
            values[q['id']] = normalized_weights(scores)
            if query_index % 100 == 0:
                print(f'Reranking {query_index}/{len(samples["queries"])}', flush=True)
        del ranker
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        weight_record = {
            'contract': weight_contract,
            'weights': values,
        }
        save_json(weights_path, weight_record)
    return samples, plan, checked, weight_record


def run_training(config, args):
    validate_config(config)
    c = config['correction']
    resume = getattr(args, 'resume', None)
    output = (
        Path(resume).expanduser().resolve().parent
        if resume
        else resolve(c['save_dir']) / 'runs' / config['run_id'] / 'uv'
    )
    rank, world_size = distributed_context()
    if rank == 0 and not resume:
        output.mkdir(parents=True, exist_ok=False)
    if world_size > 1:
        dist.barrier()
    import fcntl
    with ((output / 'run.lock').open('a') if rank == 0 else nullcontext()) as lock:
        if rank == 0:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if rank == 0:
                samples, plan, checked, weight_record = prepare_training(config, args, output)
            if world_size > 1:
                dist.barrier()
            if rank != 0:
                samples = json.loads((output / 'samples.json').read_text())
                plan = json.loads((output / 'composition_plan.json').read_text())
                checked = json.loads((output / 'adapter_manifest.json').read_text())
                weight_record = json.loads((output / 'weights.json').read_text())
            torch.manual_seed(config['seed'])
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from src.utils import USER_PROMPT_LORA, get_model_path
            base_path = get_model_path(args.model_name, config)
            base = AutoModelForCausalLM.from_pretrained(
                base_path,
                torch_dtype=torch.float32,
                device_map={'': int(os.environ.get('LOCAL_RANK', 0))},
                local_files_only=True,
            )
            tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            names = [
                name
                for name, module in base.named_modules()
                if isinstance(module, torch.nn.Linear)
                and name.rsplit('.', 1)[-1] in config['train']['target_modules']
            ]
            model = CorrectionModel(base, names, c['precisions'], c['p'], c['v_init_std'])
            fit = [q for q in samples['queries'] if q['partition'] == 'fit']
            contract_data = {
                'correction': c,
                'seed': config['seed'],
                'adapters': checked,
                'weights': weight_record,
                'server': base_path,
            }
            contract = contract_data
            trainer = Trainer(
                model,
                tokenizer,
                fit,
                weight_record['weights'],
                AdapterBank(checked, names),
                config,
                output,
                contract,
                USER_PROMPT_LORA,
                validation_queries=[
                    q
                    for q in samples['queries']
                    if q['partition'] == 'reliability'
                ],
                composition_plan=plan,
            )
            if resume:
                trainer.restore(resume)
            else:
                trainer.checkpoint()
            if rank == 0:
                save_json(output / 'training_contract.json', contract_data)
            if rank == 0:
                save_json(
                    output / 'run.json',
                    {
                        'status': 'running',
                        'contract': contract,
                        'fit_queries': len(fit),
                        'reliability_queries': len(samples['queries']) - len(fit),
                    },
                )
            trainer.run()
            if rank == 0:
                save_json(
                    output / 'run.json',
                    {
                        'status': 'completed',
                        'contract': contract,
                        'epochs': trainer.epoch,
                        'steps': trainer.step,
                        'stop_reason': 'early_stopping' if trainer.early_stop['stopped'] else 'max_epochs',
                        'best_epoch': trainer.early_stop['best_epoch'],
                        'best_validation_loss': trainer.early_stop['best_loss'],
                    },
                )
            config['outputs'] = {
                'correction_checkpoint': str(output / 'checkpoint.pt')
            }
        except BaseException as exc:
            if rank == 0:
                save_json(
                    output / 'run.json',
                    {'status': 'failed', 'error': str(exc)},
                )
            raise
