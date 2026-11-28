"""Public document-LoRA training engine, independent of U/V optimization.

Prepare a fixed random combination plan, then train only its required
(document, precision) pairs. --plan-only performs CPU preparation only.
"""

import gc
import math
from pathlib import Path
import time

import torch

from .data import digest


def paired_initialization(model, seed):
    """Same CPU initialization for a document across different base precisions."""
    for name, layer in model.named_modules():
        if not hasattr(layer, 'lora_A') or 'default' not in layer.lora_A:
            continue
        A = layer.lora_A['default'].weight
        B = layer.lora_B['default'].weight
        layer_seed = int(digest([seed, name])[:16], 16)
        generator = torch.Generator(device='cpu').manual_seed(layer_seed)
        initial = torch.empty(A.shape, dtype=torch.float32)
        torch.nn.init.kaiming_uniform_(initial, a=math.sqrt(5), generator=generator)
        with torch.no_grad():
            A.data = initial.to(A.device)
            B.data = torch.zeros(B.shape, dtype=torch.float32, device=B.device)


class PublicLoRASession:
    """Cache one quantized base and train one fresh adapter per task."""

    def __init__(self, config, precision):
        from peft import prepare_model_for_kbit_training
        from transformers import AutoTokenizer
        from src.quant.backend import load_model

        self.config, self.precision = config, precision
        self.wrapper, base, _ = load_model(config['quant'], precision, 'cuda:0')
        self.base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            config['quant']['base_model_path'],
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def train_one(self, passage, augmentation, augment_model, output, seed):
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import TrainingArguments, set_seed
        from trl import SFTTrainer
        from src.train import Document, DocCluster

        c = self.config['train']
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        set_seed(seed)
        document = Document(passage, augmentation, augment_model)
        dataset = DocCluster(
            'public', str(document.id), [document]
        ).get_train_data(self.tokenizer)
        if not len(dataset):
            raise ValueError('First document augmentation has no trainable sequences')
        model = get_peft_model(
            self.base,
            LoraConfig(
                r=c['lora_rank'],
                lora_alpha=c['lora_alpha'],
                target_modules=c['target_modules'],
                lora_dropout=0,
                task_type=TaskType.CAUSAL_LM,
            ),
        )
        trainer = None
        try:
            paired_initialization(model, seed)
            arguments = TrainingArguments(
                output_dir=str(output / 'scratch'),
                overwrite_output_dir=True,
                save_strategy='no',
                report_to='none',
                per_device_train_batch_size=c['batch_size'],
                gradient_accumulation_steps=1,
                learning_rate=float(c['lr']),
                num_train_epochs=self.config['correction']['public_lora']['epochs'],
                bf16=True,
                seed=seed,
                data_seed=seed,
                dataloader_num_workers=0,
                label_names=['labels'],
                logging_steps=20,
                disable_tqdm=True,
            )
            trainer = SFTTrainer(
                model=model,
                args=arguments,
                train_dataset=dataset,
                processing_class=self.tokenizer,
            )
            result = trainer.train()
            model.save_pretrained(output, safe_serialization=True)
            return {
                'training_sequences': len(dataset),
                'training_metrics': result.metrics,
            }
        finally:
            self.base = model.unload()
            if hasattr(self.base, 'peft_config'):
                delattr(self.base, 'peft_config')
            del trainer, model, dataset
            gc.collect()
            torch.cuda.empty_cache()


def task_contract(config, key, bits, document):
    return {
        'document': key,
        'precision': bits,
        'epochs': config['correction']['public_lora']['epochs'],
        'base_model_path': config['quant']['model_paths'][bits],
        'seed': int(digest([config['seed'], key])[:8], 16),
        'training': {
            field: config['train'][field]
            for field in [
                'lora_rank',
                'lora_alpha',
                'target_modules',
                'lr',
                'batch_size',
            ]
        },
    }


def contract_matches(saved, expected):
    """Compare the fields that define a task while tolerating legacy extras."""

    return all(saved.get(key) == value for key, value in expected.items())


def adapter_directory(config, key, bits, document):
    from .data import resolve

    subset, document_id = key.rsplit('/', 1)
    return (
        resolve(config['correction']['public_lora']['adapter_dir'])
        / subset
        / f'doc_id={document_id}'
        / f'{bits}bit'
    )


def reusable_adapter(folder, contract):
    """Reuse only complete adapters whose saved contract still matches."""

    import json

    folder = Path(folder)
    required = [
        folder / 'metadata.json',
        folder / 'adapter_config.json',
        folder / 'adapter_model.safetensors',
    ]
    if not any(path.exists() for path in required):
        return False
    if not all(path.is_file() for path in required):
        raise ValueError(f'Incomplete saved adapter: {folder}')
    metadata = json.loads(required[0].read_text())
    if not contract_matches(metadata['contract'], contract):
        raise ValueError(f'Saved adapter recipe mismatch: {folder}')
    return True


def prepare_outputs(config, output, samples=None):
    """CPU-only plan and first-augmentation materialization; no base model load."""

    import json
    import ijson
    from collections import Counter
    from tqdm import tqdm
    from .data import sample_queries, build_composition_plan, resolve
    from .train import save_json

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'samples.json').exists():
        samples = json.loads((output / 'samples.json').read_text())
        if samples['sampling'] != dict(
            config['correction']['data'], seed=config['seed']
        ):
            raise ValueError('Sampling settings changed; use a new preparation directory')
    else:
        samples = sample_queries(config) if samples is None else samples
        save_json(output / 'samples.json', samples)
    plan = build_composition_plan(samples, config)
    save_json(output / 'composition_plan.json', plan)
    # Materialize first augmentation once. Keep this small relative to all source data.
    aug_path = output / 'augmentations.json'
    if not aug_path.exists():
        first = {}
        root = (
            resolve(config['paths']['dataset_dir'])
            / config['correction']['data']['split']
        )
        for path in sorted(root.glob('*/*/aug.json')):
            subset = str(path.parent.relative_to(root))
            with path.open('rb') as f:
                for q in ijson.items(f, 'item', use_float=True):
                    for a in q['augments']:
                        key = f'{subset}/{a["id"]}'
                        if key in samples['documents'] and key not in first:
                            first[key] = a
        save_json(aug_path, first)
    else:
        first = json.loads(aug_path.read_text())
    # A private preparation step may remove queries/documents with incomplete augmentation.
    first = {key: first[key] for key in samples['documents']}
    save_json(aug_path, first)
    missing = []
    for key, augmentation in first.items():
        if (
            not augmentation.get('llama3.2-1b-instruct_rewrite')
            or not augmentation.get('llama3.2-1b-instruct_qa')
        ):
            missing.append(key)
    by_doc = Counter(task['document'] for task in plan['tasks'])
    by_precision = Counter(str(task['precision']) for task in plan['tasks'])
    # FP32 LoRA payload from layer dimensions; add safetensors/config overhead separately.
    model_config = json.loads(
        (resolve(config['quant']['base_model_path']) / 'config.json').read_text()
    )
    hidden_size = model_config['hidden_size']
    intermediate_size = model_config['intermediate_size']
    layers = model_config['num_hidden_layers']
    if set(config['train']['target_modules']) != {
        'up_proj',
        'gate_proj',
        'down_proj',
    }:
        raise ValueError('Size estimate currently supports the three configured MLP targets')
    payload = (
        layers
        * 3
        * config['train']['lora_rank']
        * (hidden_size + intermediate_size)
        * 4
    )
    missing_keys = set(missing)
    task_count = len(plan['tasks'])
    summary = {
        'queries': len(samples['queries']),
        'unique_documents': len(samples['documents']),
        'tasks': task_count,
        'tasks_by_precision': dict(by_precision),
        'documents_by_lora_count': dict(Counter(by_doc.values())),
        'fp32_payload_bytes_per_adapter': payload,
        'estimated_bytes': task_count * (payload + 25000),
        'reuse_check': 'deferred_to_worker',
        'incomplete_first_augmentation_documents': len(missing),
        'incomplete_augmentation_tasks': sum(
            task['document'] in missing_keys for task in plan['tasks']
        ),
    }
    save_json(output / 'plan_summary.json', summary)
    save_json(output / 'missing_augmentations.json', missing)
    index_path = output / 'index.json'
    index = {'documents': {}}
    index.update(
        samples_file='samples.json',
        plan_file='composition_plan.json',
    )
    save_json(index_path, index)
    return samples, plan, first, summary


def run_preparation(config, args):
    import json
    import fcntl
    from .data import resolve, plan_recipe
    from .train import save_json

    c = config['correction']
    recipe = plan_recipe(config)
    if (
        any(value is None for value in recipe.values())
        or c['public_lora']['epochs'] is None
        or c['data']['reliability_ratio'] is None
    ):
        raise ValueError(
            'Set data/combination recipe and public LoRA epochs; '
            'U/V optimizer settings are not required'
        )
    output = (
        resolve(args.preparation_dir)
        if args.preparation_dir
        else resolve(c['public_lora']['index_file']).parent
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'prepare.lock').open('a') as lock:
        # The preparation directory is shared by plan-only and training runs.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        samples, plan, augmentations, summary = prepare_outputs(config, output)
        print(json.dumps(summary, indent=2), flush=True)
        if args.plan_only:
            return
        if summary['incomplete_first_augmentation_documents']:
            raise ValueError(
                'Resolve missing_augmentations.json before training; '
                'no document is silently skipped'
            )
        index_path = output / 'index.json'
        index = json.loads(index_path.read_text())
        session = None
        current = None
        completed = 0
        for task in sorted(
            plan['tasks'],
            key=lambda item: (item['precision'], item['document']),
        ):
            key, bits = task['document'], task['precision']
            folder = adapter_directory(config, key, bits, samples['documents'][key])
            contract = task_contract(config, key, bits, samples['documents'][key])
            if not reusable_adapter(folder, contract):
                if bits != current:
                    session = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    session = PublicLoRASession(config, bits)
                    current = bits
                result = session.train_one(
                    samples['documents'][key]['passage'],
                    augmentations[key],
                    args.augment_model,
                    folder,
                    contract['seed'],
                )
                meta = {'contract': contract, 'result': result}
                save_json(folder / 'metadata.json', meta)
            entry = {
                field: contract[field]
                for field in ['epochs', 'base_model_path']
            }
            entry['path'] = str(folder)
            index['documents'].setdefault(key, {})[str(bits)] = entry
            completed += 1
            if completed % 100 == 0:
                save_json(index_path, index)
            print(f'Public LoRA ready: {key}/{bits}', flush=True)
        save_json(index_path, index)
        save_json(
            output / 'run.json',
            {
                'status': 'completed',
                'tasks': len(plan['tasks']),
                'index': str(index_path),
            },
        )
        config['outputs'] = {'public_lora_index': str(index_path)}


def _read_preparation(output):
    import json

    output = Path(output)
    samples = json.loads((output / 'samples.json').read_text())
    plan = json.loads((output / 'composition_plan.json').read_text())
    augmentations = json.loads((output / 'augmentations.json').read_text())
    return output, samples, plan, augmentations


def write_worker_tasks(config, preparation_dir, task_dir, worker_count=None):
    """Partition the fixed plan into serial task lists for shell workers."""

    from .data import resolve

    import json
    output, samples, plan, _ = _read_preparation(resolve(preparation_dir))
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)

    gpus = config['correction']['public_lora']['gpus']
    workers_per_gpu = config['correction']['public_lora']['workers_per_gpu']
    precisions = config['correction']['precisions']
    configured_workers = len(gpus) * workers_per_gpu
    worker_count = configured_workers if worker_count is None else worker_count
    if not isinstance(worker_count, int) or worker_count <= 0:
        raise ValueError('worker_count must be a positive integer')
    worker_tasks = {worker: [] for worker in range(worker_count)}
    workers_by_precision = {
        bits: [
            worker
            for worker in range(worker_count)
            if precisions[worker % len(precisions)] == bits
        ]
        for bits in precisions
    }
    offsets = {bits: 0 for bits in precisions}
    for task in plan['tasks']:
        bits = task['precision']
        workers = workers_by_precision[bits]
        worker = workers[offsets[bits] % len(workers)]
        worker_tasks[worker].append(task)
        offsets[bits] += 1

    for worker, tasks in worker_tasks.items():
        path = task_dir / f'worker-{worker}.jsonl'
        path.write_text(
            ''.join(json.dumps(task, ensure_ascii=False) + '\n' for task in tasks)
        )
    return output, worker_count


def run_worker(config, preparation_dir, task_file, precision, worker_id,
               augment_model, status_file=None):
    """Train one serial task list; the shell script owns process parallelism."""

    import json

    from .data import resolve
    from .train import save_json

    def write_status(status, **extra):
        if status_file is None:
            return
        save_json(status_file, {
            'worker': worker_id,
            'precision': precision,
            'status': status,
            **extra,
        })

    _, samples, _, augmentations = _read_preparation(resolve(preparation_dir))
    tasks = [
        json.loads(line)
        for line in Path(task_file).read_text().splitlines()
        if line.strip()
    ]
    session = None
    completed = reused = trained = 0
    write_status('running', total=len(tasks), completed=0, reused=0, trained=0)
    try:
        if tasks and any(task['precision'] != precision for task in tasks):
            raise ValueError(f'{task_file}: mixed precision task list')
        for task in tasks:
            key = task['document']
            bits = task['precision']
            folder = adapter_directory(config, key, bits, samples['documents'][key])
            contract = task_contract(config, key, bits, samples['documents'][key])
            if reusable_adapter(folder, contract):
                reused += 1
                completed += 1
                if completed % 100 == 0 or completed == len(tasks):
                    write_status(
                        'running', total=len(tasks), completed=completed,
                        reused=reused, trained=trained,
                    )
                continue

            if session is None:
                session = PublicLoRASession(config, precision)
            result = session.train_one(
                samples['documents'][key]['passage'],
                augmentations[key],
                augment_model,
                folder,
                contract['seed'],
            )
            save_json(
                folder / 'metadata.json',
                {
                    'contract': contract,
                    'result': result,
                    'worker': worker_id,
                },
            )
            trained += 1
            completed += 1
            if completed % 100 == 0 or completed == len(tasks):
                write_status(
                    'running', total=len(tasks), completed=completed,
                    reused=reused, trained=trained,
                )
        write_status(
            'completed', total=len(tasks), completed=completed,
            reused=reused, trained=trained,
        )
    except BaseException as exc:
        write_status(
            'failed', total=len(tasks), completed=completed,
            reused=reused, trained=trained,
            error=f'{type(exc).__name__}: {exc}',
        )
        raise
    finally:
        del session


def publish_index(config, preparation_dir):
    """Publish completed task metadata after all shell workers finish."""

    import json

    from .data import resolve
    from .train import save_json

    output, samples, plan, _ = _read_preparation(resolve(preparation_dir))
    index_path = output / 'index.json'
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {'documents': {}}
    )
    for task in plan['tasks']:
        key, bits = task['document'], task['precision']
        folder = adapter_directory(config, key, bits, samples['documents'][key])
        contract = task_contract(config, key, bits, samples['documents'][key])
        if reusable_adapter(folder, contract):
            index['documents'].setdefault(key, {})[str(bits)] = {
                'epochs': contract['epochs'],
                'base_model_path': contract['base_model_path'],
                'path': str(folder),
            }
        else:
            index['documents'].get(key, {}).pop(str(bits), None)
    index.update(samples_file='samples.json', plan_file='composition_plan.json')
    save_json(index_path, index)
    return index_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=None)
    parser.add_argument('--preparation-dir', required=True)
    parser.add_argument('--augment-model', default='llama3.2-1b-instruct')
    parser.add_argument('--task-file')
    parser.add_argument('--precision', type=int)
    parser.add_argument('--worker-id', type=int, default=0)
    parser.add_argument('--worker-count', type=int)
    parser.add_argument('--status-file')
    parser.add_argument('--task-dir')
    parser.add_argument('--write-task-files', action='store_true')
    parser.add_argument('--publish-index', action='store_true')
    args = parser.parse_args()

    from src.runtime import load_config

    config = load_config(args.config)
    if args.write_task_files:
        if not args.task_dir:
            parser.error('--write-task-files requires --task-dir')
        write_worker_tasks(
            config,
            args.preparation_dir,
            args.task_dir,
            worker_count=args.worker_count,
        )
    elif args.publish_index:
        print(publish_index(config, args.preparation_dir))
    elif args.task_file:
        if args.precision is None:
            parser.error('--task-file requires --precision')
        run_worker(
            config,
            args.preparation_dir,
            args.task_file,
            args.precision,
            args.worker_id,
            args.augment_model,
            status_file=args.status_file,
        )
    else:
        parser.error('choose --write-task-files, --publish-index, or --task-file')


if __name__ == '__main__':
    main()
