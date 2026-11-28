"""Versioned local knowledge updates with a device-wide clustering error bound."""
import copy
import gc
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data import PreparedDataset, dataset_split, load_dataset
from src.runtime import PROJECT_ROOT


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def version_spec(config, dataset, subset, model, augment_model):
    return {
        'dataset': dataset, 'subset': subset, 'model': model,
        'augment_model': augment_model, 'split': dataset_split(config),
        'capacity': config['offline']['clustering']['C'],
        'device_bits': {str(k): v for k, v in config['offline']['device_bits'].items()},
        'server_model': config['models'][model],
        'quantized_models': {str(k): str(v) for k, v in config['quant']['model_paths'].items()},
        'correction': config['online']['correction_checkpoint'],
        'reliability': config['online']['reliability_file'],
        'mask_reliability': config['train'].get('reliability_file')
    }


def load_version(path, config, dataset, subset, model, augment_model):
    path = Path(path).expanduser().resolve()
    state = json.loads((path / 'version.json').read_text(encoding='utf-8'))
    if not state['complete']:
        raise ValueError('Update version has not finished training')
    if state['spec'] != version_spec(config, dataset, subset, model, augment_model):
        raise ValueError('Update version does not match the dataset, backbone or correction settings')
    data = PreparedDataset.__new__(PreparedDataset)
    data.path = path
    for field in ('documents', 'augmentations', 'devices', 'records'):
        setattr(data, field, state[field])
    return data, state


def initial_state(config, args):
    from src.utils import artifact_directories, device_precision
    if args.update_version:
        return load_version(args.update_version, config, args.dataset, args.type,
                            args.model_name, args.augment_model)
    data = load_dataset(config, args.dataset, args.type, require_devices=True)
    data, _ = data.filter_incomplete_augmentations(args.augment_model)
    capacity = config['offline']['clustering']['C']
    clusters = json.loads((data.path / f'C={capacity}/clu.json').read_text())
    loras, masks = {}, {}
    for device, assignments in clusters.items():
        if set(assignments) != set(map(str, data.devices[device])):
            raise ValueError(f'Cluster/document mismatch on device {device}')
        bits = device_precision(config, device)
        lora_dir, mask_dir = artifact_directories(config, args.dataset, args.type, args.model_name, bits)
        for doc_id, cluster_id in assignments.items():
            loras[doc_id] = str(Path(lora_dir) / f'device={device}_clu={cluster_id}')
            masks[doc_id] = str(Path(mask_dir) / f'doc_id={doc_id}.pt')
    state = {
        'spec': version_spec(config, args.dataset, args.type, args.model_name, args.augment_model),
        'clusters': clusters, 'loras': loras, 'masks': masks, 'embeddings': {}
    }
    return data, state


def group_documents(assignments):
    groups = {}
    for doc_id, cluster_id in assignments.items():
        groups.setdefault(cluster_id, []).append(doc_id)
    return groups


def cluster_cost(vectors, assignments):
    cost = 0.
    for docs in group_documents(assignments).values():
        points = np.array([vectors[doc] for doc in docs])
        cost += float(np.square(points - points.mean(axis=0)).sum())
    return cost


def mst_forest_cost(points, cluster_count):
    """Dense Prim, squared Euclidean edges; O(N^2 d) time and O(Nd) memory."""
    count = len(points)
    if count <= 1:
        return 0.
    used = np.zeros(count, dtype=bool)
    distances = np.full(count, np.inf)
    distances[0] = 0.
    edges = []
    for step in range(count):
        node = int(np.argmin(np.where(used, np.inf, distances)))
        if step:
            edges.append(distances[node])
        used[node] = True
        squared = np.square(points - points[node]).sum(axis=1)
        distances = np.minimum(distances, squared)
    return float(np.sort(edges)[:count - cluster_count].sum())


def recluster(vectors, assignments, region, capacity, seed):
    from k_means_constrained import KMeansConstrained
    groups = group_documents(assignments)
    cluster_ids = sorted(region.intersection(groups))
    docs = [doc for cluster in cluster_ids for doc in groups[cluster]]
    if len(cluster_ids) <= 1:
        return assignments
    points = np.array([vectors[doc] for doc in docs])
    centers = np.array([np.mean([vectors[doc] for doc in groups[c]], axis=0) for c in cluster_ids])
    labels = KMeansConstrained(
        n_clusters=len(cluster_ids), size_min=1, size_max=capacity,
        init=centers, n_init=1, random_state=seed
    ).fit_predict(points)
    proposed = dict(assignments)
    # Preserve IDs of any unchanged clusters before assigning remaining labels.
    new_groups = {label: {doc for doc, value in zip(docs, labels) if value == label}
                  for label in range(len(cluster_ids))}
    available = list(cluster_ids)
    mapping = {}
    for label, members in new_groups.items():
        for cluster in available:
            if members == set(groups[cluster]):
                mapping[label] = cluster
                available.remove(cluster)
                break
    for label in new_groups:
        if label not in mapping:
            mapping[label] = available.pop(0)
    for doc, label in zip(docs, labels):
        proposed[doc] = mapping[int(label)]
    if cluster_cost(vectors, proposed) < cluster_cost(vectors, assignments):
        return proposed
    return assignments


def document_vectors(vectorizer, passages):
    if vectorizer is None:
        return np.zeros((len(passages), 1))
    return vectorizer.transform(passages).toarray()


def apply_change(data, state, event, vectorizer, capacity, epsilon, seed):
    device = str(event['device'])
    doc_id = str(event['id'])
    operation = event['operation']
    assignments = dict(state['clusters'][device])
    groups = group_documents(assignments)
    region = set()
    vectors = {}
    if assignments:
        points = document_vectors(vectorizer, [data.passage(doc) for doc in assignments])
        vectors = dict(zip(assignments, points))
    original_centers = {c: np.mean([vectors[doc] for doc in docs], axis=0)
                        for c, docs in groups.items()}
    next_cluster = max(groups, default=-1) + 1

    if operation in ('delete', 'modify'):
        region.add(assignments[doc_id])
    if operation in ('insert', 'modify'):
        new_vector = document_vectors(vectorizer, [event['passage']])[0]
        if groups:
            nearest = min(sorted(groups), key=lambda c: np.square(new_vector - original_centers[c]).sum())
        else:
            nearest = next_cluster
        region.add(nearest)

    if operation in ('delete', 'modify'):
        del assignments[doc_id]
        del data.documents[doc_id]
        del data.augmentations[doc_id]
        vectors.pop(doc_id)
    if operation in ('insert', 'modify'):
        data.documents[doc_id] = {'id': doc_id, 'passage': event['passage']}
        data.augmentations[doc_id] = dict(event['augmentation'], id=doc_id)
        vectors[doc_id] = new_vector
        assignments[doc_id] = nearest
        counts = {cluster: sum(value == cluster for value in assignments.values()) for cluster in region}
        if counts[nearest] > capacity:
            available = [cluster for cluster in sorted(region) if counts[cluster] < capacity]
            if available:
                # Use a free slot in H before reclustering with the existing cluster count.
                target = min(available, key=lambda c: np.square(new_vector - original_centers[c]).sum())
            else:
                target = next_cluster
                region.add(target)
            assignments[doc_id] = target

    # Splits/removal of empty clusters determine t; expansion keeps this t fixed.
    cluster_count = len(set(assignments.values()))
    points = np.array(list(vectors.values()))
    forest = mst_forest_cost(points, cluster_count)
    history = []
    while assignments:
        assignments = recluster(vectors, assignments, region, capacity, seed)
        cost = cluster_cost(vectors, assignments)
        bound = max(0., (cost - forest / 2) / len(assignments))
        history.append({'clusters': sorted(region), 'J': cost, 'F': forest, 'bound': bound})
        print(f'Update device={device}: region={len(region)}, J={cost:.6f}, bound={bound:.6f}', flush=True)
        current = group_documents(assignments)
        outside = set(current) - region
        if bound <= epsilon or not outside:
            break
        centers = {c: np.mean([vectors[doc] for doc in docs], axis=0)
                   for c, docs in current.items()}
        inside = set(current).intersection(region)
        region_centers = [centers[h] for h in inside]
        if not region_centers:  # Deleting a singleton leaves its old centroid as the expansion anchor.
            region_centers = [original_centers[h] for h in region]
        neighbor = min(sorted(outside), key=lambda c: min(
            np.square(centers[c] - center).sum() for center in region_centers
        ))
        region.add(neighbor)

    state['clusters'][device] = assignments
    data.devices[device] = list(assignments)
    final_bound = history[-1]['bound'] if history else None
    return {
        'device': device, 'operation': operation, 'id': doc_id,
        'N': len(assignments), 't': cluster_count, 'epsilon': epsilon,
        'bound': final_bound, 'threshold_met': final_bound is not None and final_bound <= epsilon,
        'empty_corpus': not assignments, 'history': history
    }


def validate_events(events, data, augment_model):
    owners = {str(doc): device for device, docs in data.devices.items() for doc in docs}
    if not isinstance(events, list) or not events:
        raise ValueError('Update file must contain a nonempty list of operations')
    for event in events:
        device, doc_id = str(event['device']), str(event['id'])
        operation = event['operation']
        if device not in data.devices or operation not in ('insert', 'delete', 'modify'):
            raise ValueError('Unknown device or update operation')
        if not doc_id or Path(doc_id).name != doc_id or doc_id in ('.', '..'):
            raise ValueError('Document ID must be a filename component')
        if operation == 'insert' and doc_id in owners:
            raise ValueError(f'Document already exists: {doc_id}')
        if operation in ('delete', 'modify') and owners.get(doc_id) != device:
            raise ValueError(f'Document {doc_id} is not owned by device {device}')
        if operation in ('insert', 'modify'):
            augmentation = event['augmentation']
            qa = augmentation.get(augment_model + '_qa')
            if not event['passage'].strip() or not augmentation.get(augment_model + '_rewrite'):
                raise ValueError('New content requires a passage and rewrite')
            if not isinstance(qa, list) or not qa:
                raise ValueError('New content requires augmented QA pairs')
            for pair in qa:
                if not pair.get('question') or pair.get('answer') is None or pair['answer'] == '':
                    raise ValueError('Augmented QA pairs require question and answer')
            owners[doc_id] = device
        else:
            del owners[doc_id]


def train_changed(data, state, original, original_documents, original_augmentations, config, args, artifact_dir):
    from src.train import Document, DocCluster, train_lora, train_mask_with_fixed_lora_cluster
    from src.quant import load_quantized_model
    from src.utils import device_precision, get_model_path
    import torch

    if Path(get_model_path(args.model_name, config)).resolve() != Path(config['quant']['base_model_path']).resolve():
        raise ValueError('Quantized and server backbones must match')
    changed = []
    for device, assignments in state['clusters'].items():
        old_groups = group_documents(original[device])
        for cluster, docs in group_documents(assignments).items():
            same_members = set(docs) == set(old_groups.get(cluster, []))
            same_content = all(data.documents[doc] == original_documents.get(doc)
                               and data.augmentations[doc] == original_augmentations.get(doc) for doc in docs)
            if not same_members or not same_content:
                changed.append((device, cluster, docs))

    training_config = copy.deepcopy(config)
    training_config['train']['lora_output_dir'] = str(artifact_dir / 'training' / 'lora')
    training_config['train']['mask_output_dir'] = str(artifact_dir / 'training' / 'masks')
    for bits in sorted({device_precision(config, device) for device, _, _ in changed}):
        model, tokenizer = load_quantized_model(bits=bits, device=args.gpu, for_training=True, config=config)
        lora_dir = artifact_dir / 'adapters' / f'{bits}bit'
        mask_dir = artifact_dir / 'masks' / f'{bits}bit'
        lora_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        try:
            for device, cluster, docs in changed:
                if device_precision(config, device) != bits:
                    continue
                print(f'Retraining device={device}, cluster={cluster}, documents={len(docs)}, bits={bits}', flush=True)
                documents = [Document(data.passage(doc), data.augmentation(doc), args.augment_model) for doc in docs]
                group = DocCluster(device, cluster, documents)
                train_lora(group, model, tokenizer, str(lora_dir), training_config)
                train_mask_with_fixed_lora_cluster(group, model, tokenizer, str(lora_dir), str(mask_dir),
                                                   training_config, source_bits=bits)
                for doc in docs:
                    state['loras'][doc] = str(lora_dir / f'device={device}_clu={cluster}')
                    state['masks'][doc] = str(mask_dir / f'doc_id={doc}.pt')
        finally:
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    return [{'device': device, 'cluster': cluster, 'documents': docs} for device, cluster, docs in changed]


def run_update(config, args):
    update_id = args.update_id
    if not update_id or Path(update_id).name != update_id or update_id in ('.', '..'):
        raise ValueError('--update-id must be a new directory name')
    if not np.isfinite(args.update_epsilon) or args.update_epsilon < 0:
        raise ValueError('--update-epsilon must be finite and nonnegative')
    events = json.loads(Path(args.update_file).read_text(encoding='utf-8'))
    data, state = initial_state(config, args)
    validate_events(events, data, args.augment_model)
    capacity = state['spec']['capacity']
    if capacity < 1:
        raise ValueError('Cluster capacity must be positive')
    for assignments in state['clusters'].values():
        if any(len(docs) > capacity for docs in group_documents(assignments).values()):
            raise ValueError('Initial clusters exceed the configured capacity')

    version_dir = PROJECT_ROOT / 'datasets' / 'updates' / update_id
    artifact_dir = Path(config['paths']['artifact_root']) / 'updates' / update_id
    if version_dir.exists() or artifact_dir.exists():
        raise FileExistsError('Update ID already exists; choose a new ID to preserve previous versions')
    version_dir.mkdir(parents=True)
    artifact_dir.mkdir(parents=True)
    original = copy.deepcopy(state['clusters'])
    original_documents = copy.deepcopy(data.documents)
    original_augmentations = copy.deepcopy(data.augmentations)
    state.update(complete=False, parent=args.update_version, update_id=update_id,
                 source=str(data.path), events=events, reports=[])
    save_json(version_dir / 'version.json', state)

    vectorizers = {}
    seed = config['offline']['clustering']['random_seed']
    for event in events:
        device = str(event['device'])
        if device not in vectorizers:
            if device in state['embeddings']:
                vectorizers[device] = joblib.load(state['embeddings'][device])
            else:
                passages = [data.passage(doc) for doc in data.devices[device]]
                if not passages:
                    passages = [event['passage']]
                try:
                    vectorizers[device] = TfidfVectorizer(stop_words='english', max_features=5000).fit(passages)
                except ValueError as error:
                    if 'empty vocabulary' not in str(error):
                        raise
                    # An empty fixed vocabulary has no semantic dimensions, including on later updates.
                    vectorizers[device] = None
                    print(f'Device {device}: empty TF-IDF vocabulary; using fixed zero vectors.', flush=True)
                embedding_path = artifact_dir / 'embeddings' / f'device={device}.joblib'
                embedding_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(vectorizers[device], embedding_path)
                state['embeddings'][device] = str(embedding_path)
        print(f"Applying {event['operation']}: device={device}, document={event['id']}", flush=True)
        report = apply_change(data, state, event, vectorizers[device], capacity, args.update_epsilon, seed)
        state['reports'].append(report)

    # Queries remain unchanged; document knowledge is stored separately from QA references.
    state['records'] = [{k: v for k, v in row.items() if k not in ('passages', 'augments')}
                        for row in data.records]
    for field in ('documents', 'augmentations', 'devices'):
        state[field] = getattr(data, field)
    for field in ('loras', 'masks'):
        state[field] = {doc: path for doc, path in state[field].items() if doc in data.documents}
    save_json(version_dir / 'version.json', state)
    state['retrained'] = train_changed(data, state, original, original_documents, original_augmentations,
                                       config, args, artifact_dir)
    for path in list(state['loras'].values()) + list(state['masks'].values()):
        if not Path(path).exists():
            raise FileNotFoundError(f'Missing update resource: {path}')
    state['complete'] = True
    save_json(version_dir / 'version.json', state)
    config['outputs'] = {'update_version': str(version_dir), 'artifacts': str(artifact_dir)}
    print(f'Update complete: {version_dir}', flush=True)
