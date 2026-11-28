"""Prepared dataset access without model imports.

Runtime inputs are docs.json, aug.json and (for device workflows) devices.json.
The private preparation manifest and gold annotations are never required.
"""
import json
import os
import copy
from pathlib import Path
from src.runtime import PROJECT_ROOT


def select_queries(records, args):
    """Select one QA interval while preserving original query identifiers."""
    records = list(records)
    start = getattr(args, "query_start", 0)
    end = getattr(args, "query_end", None)
    end = len(records) if end is None else end
    if not 0 <= start < end <= len(records):
        raise ValueError(f"Invalid QA interval [{start}, {end}) for {len(records)} queries")
    return [
        dict(records[index], qid=records[index].get(
            "qid", records[index].get("test_id", index + 1)
        ))
        for index in range(start, end)
    ]


def dataset_split(config, split=None):
    value = split or config.get('data', {}).get('split', 'test')
    if value not in ('train', 'test'):
        raise ValueError(f'Unsupported dataset split: {value}')
    return value


def subset_path(config, dataset_name, dataset_type, split=None):
    for value in (dataset_name, dataset_type):
        if not value or Path(value).name != value or value in ('.', '..'):
            raise ValueError(f'Invalid dataset component: {value}')
    root = Path(config['paths']['dataset_dir']).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root / dataset_split(config, split) / dataset_name / dataset_type


class PreparedDataset:
    """Canonical documents plus first-occurrence augmentation index.

Iteration follows original query order for compatibility with existing consumers.
A first null QA is retained; later augmentation versions do not replace it.
"""
    def __init__(self, path, require_devices=False, device_count=8):
        self.path = Path(path)
        self.records = json.loads((self.path / 'aug.json').read_text())
        docs = json.loads((self.path / 'docs.json').read_text())
        self.documents = {str(doc['id']): doc for doc in docs}
        if len(self.documents) != len(docs):
            raise ValueError('Duplicate canonical document IDs')
        self.augmentations = {}
        for record in self.records:
            passages, augmentations = record['passages'], record['augments']
            if [str(p['id']) for p in passages] != [str(a['id']) for a in augmentations]:
                raise ValueError('Passage/augmentation order mismatch')
            for passage in passages:
                key = str(passage['id'])
                if key not in self.documents or passage['passage'] != self.documents[key]['passage']:
                    raise ValueError(f'Passage differs from docs.json: {key}')
            for augmentation in augmentations:
                self.augmentations.setdefault(str(augmentation['id']), augmentation)
        if set(self.augmentations) != set(self.documents):
            raise ValueError('Document and augmentation ID sets differ')
        self.devices = None
        device_file = self.path / 'devices.json'
        if device_file.exists():
            self.devices = json.loads(device_file.read_text())
            if set(self.devices) != {str(i) for i in range(device_count)}:
                raise ValueError(f'Expected device IDs 0..{device_count-1}')
            assigned = [str(i) for ids in self.devices.values() for i in ids]
            if len(assigned) != len(set(assigned)) or set(assigned) != set(self.documents):
                raise ValueError('Device mapping must be disjoint and cover every document')
        elif require_devices:
            raise FileNotFoundError(f'{device_file}: this split has no device libraries')

    def __iter__(self):
        return iter(self.records)

    def __len__(self):
        return len(self.records)

    def passage(self, doc_id):
        return self.documents[str(doc_id)]['passage']

    def augmentation(self, doc_id):
        return self.augmentations[str(doc_id)]

    def summary(self, model_name):
        missing = [key for key, a in self.augmentations.items()
                   if not a.get(model_name + '_rewrite') or not isinstance(a.get(model_name + '_qa'), list)]
        return {'path': str(self.path), 'queries': len(self.records),
                'documents': len(self.documents),
                'device_sizes': None if self.devices is None else {k:len(v) for k,v in self.devices.items()},
                'first_augmentation_incomplete': len(missing),
                'first_augmentation_incomplete_ids': missing}


    def filter_incomplete_augmentations(self, augment_model):
        """Return an in-memory view containing only docs with usable first augments."""
        rewrite_key = augment_model + '_rewrite'
        qa_key = augment_model + '_qa'

        def reasons(augmentation):
            result = []
            rewrite = augmentation.get(rewrite_key)
            if not isinstance(rewrite, str) or not rewrite.strip():
                result.append('missing_rewrite')
            qa = augmentation.get(qa_key)
            if not isinstance(qa, list) or not qa:
                result.append('missing_qa')
            else:
                for index, item in enumerate(qa):
                    if not isinstance(item, dict):
                        result.append(f'invalid_qa_{index}')
                        continue
                    question = item.get('question')
                    answer = item.get('answer')
                    if not isinstance(question, str) or not question.strip():
                        result.append(f'invalid_question_{index}')
                    if answer is None or (isinstance(answer, str) and not answer.strip()):
                        result.append(f'invalid_answer_{index}')
            return result

        invalid = {
            key: {'reasons': reasons(augmentation)}
            for key, augmentation in self.augmentations.items()
        }
        invalid = {key: value for key, value in invalid.items() if value['reasons']}
        owners = {}
        if self.devices is not None:
            for device, documents in self.devices.items():
                for doc_id in documents:
                    owners.setdefault(str(doc_id), []).append(str(device))
        for key, item in invalid.items():
            item['devices'] = owners.get(key, [])

        valid_ids = set(self.documents) - set(invalid)
        view = copy.copy(self)
        view.documents = {
            key: value for key, value in self.documents.items() if key in valid_ids
        }
        view.augmentations = {
            key: value for key, value in self.augmentations.items() if key in valid_ids
        }
        if self.devices is not None:
            view.devices = {
                device: [str(doc_id) for doc_id in documents if str(doc_id) in valid_ids]
                for device, documents in self.devices.items()
            }

        filtered_records = []
        affected_queries = []
        for record in self.records:
            filtered = copy.deepcopy(record)
            original_ids = [str(item['id']) for item in record['passages']]
            filtered['passages'] = [
                item for item in record['passages'] if str(item['id']) in valid_ids
            ]
            filtered['augments'] = [
                item for item in record['augments'] if str(item['id']) in valid_ids
            ]
            removed = [doc_id for doc_id in original_ids if doc_id not in valid_ids]
            if removed:
                affected_queries.append({
                    'qid': record.get('qid'),
                    'removed_documents': removed,
                })
            filtered_records.append(filtered)
        view.records = filtered_records
        report = {
            'filter': 'skip-empty-aug-v1',
            'augment_model': augment_model,
            'path': str(self.path),
            'original_documents': len(self.documents),
            'valid_documents': len(view.documents),
            'skipped_documents': invalid,
            'original_device_sizes': (
                None if self.devices is None
                else {key: len(value) for key, value in self.devices.items()}
            ),
            'filtered_device_sizes': (
                None if view.devices is None
                else {key: len(value) for key, value in view.devices.items()}
            ),
            'affected_queries': affected_queries,
        }
        view.filter_report = report
        return view, report


def load_dataset(config, dataset_name, dataset_type, split=None, require_devices=False,
                 augment_model=None, filter_incomplete_augmentations=False):
    data = PreparedDataset(
        subset_path(config, dataset_name, dataset_type, split),
        require_devices=require_devices,
        device_count=config.get('data', {}).get('device_count', 8),
    )
    if not filter_incomplete_augmentations:
        return data
    if not augment_model:
        raise ValueError('augment_model is required when filtering augmentations')
    data, report = data.filter_incomplete_augmentations(augment_model)
    metadata = (
        PROJECT_ROOT / 'datasets' / 'prep' / 'metadata'
        / dataset_split(config, split) / dataset_name / dataset_type
        / 'skip-empty-aug-v1.json'
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    temporary = metadata.with_name(f'{metadata.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(metadata)
    return data
