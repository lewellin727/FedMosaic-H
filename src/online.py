from src.data import load_dataset, dataset_split
import os
import math
import json
import torch
import numpy as np
from src.train import *
from src.utils import *
from src.rag import *
from src.device import *

def id2lora(doc_id, clu_data, lora_save_dir):
    for device_id, cluster in clu_data.items():
        for doc, clu_id in cluster.items():
            if str(doc_id) == str(doc):
                return os.path.join(lora_save_dir, f'device={device_id}_clu={clu_id}')
    raise ValueError(f'{doc_id} not found in cluster')



def document_artifact_paths(clu_data, config, dataset_name, dataset_type, model_name):
    """Resolve selected documents through their owning device's precision."""
    loras, masks = {}, {}
    for device_id, clusters in clu_data.items():
        bits = device_precision(config, device_id)
        lora_dir, mask_dir = artifact_directories(config, dataset_name, dataset_type, model_name, bits)
        for doc_id, cluster_id in clusters.items():
            key = str(doc_id)
            loras[key] = os.path.join(lora_dir, f'device={device_id}_clu={cluster_id}')
            masks[key] = os.path.join(mask_dir, f'doc_id={doc_id}.pt')
    return loras, masks


def online(root_dir, dataset_name, model_name, augment_model, dataset_type, config, k=5,
           query_start=0, query_end=None, evaluator=None, update_version=None):
    correction_scale = float(config.get("online", {}).get("correction_scale", 1.0))
    if not math.isfinite(correction_scale) or correction_scale < 0:
        raise ValueError("correction_scale must be finite and nonnegative")
    print(f"Online correction_scale={correction_scale}")
    save_dir = config['train']['save_dir']
    C = config['offline']['clustering']['C']
    le = config['train']['lora_epoch']
    me = config['train']['mask_epoch']
    lambda_l1 = config['train']['lambda_l1']

    if update_version:
        from src.update import load_version
        aug_data, version = load_version(update_version, config, dataset_name, dataset_type,
                                        model_name, augment_model)
        data_path = str(aug_data.path)
        clu_data = version['clusters']
        lora_by_doc, mask_by_doc = version['loras'], version['masks']
    else:
        aug_data = load_dataset(config, dataset_name, dataset_type, require_devices=True,
                                augment_model=augment_model,
                                filter_incomplete_augmentations=True)
        data_path = str(aug_data.path)
        clu_data = json.load(open(os.path.join(data_path, f'C={C}/clu.json'), 'r', encoding='utf-8'))
        lora_by_doc, mask_by_doc = document_artifact_paths(clu_data, config, dataset_name, dataset_type, model_name)
    source_by_doc = {str(doc): device_precision(config, device)
                     for device, docs in clu_data.items() for doc in docs}
    device_data = aug_data.devices

    base_model, tokenizer, generation_config = get_model(model_name, config=config)
    from src.correction.operator import load_online_corrections
    from src.correction.reliability import load_mask_reliability
    corrections = load_online_corrections(config['online']['correction_checkpoint'], base_model)
    reliability = {bits: load_mask_reliability(config['online']['reliability_file'], bits)
                   for bits in set(source_by_doc.values())}
    from FlagEmbedding import FlagReranker
    reranker = FlagReranker(
        config['rank']['rank_model_path'], 
        use_fp16=True,
        devices="cuda:0"
    )

    questions = [d['question'] for d in aug_data]
    answers = [d['answer'] for d in aug_data]
    query_end = len(questions) if query_end is None else query_end
    if not 0 <= query_start < query_end <= len(questions):
        raise ValueError('Invalid online query interval')
    questions = questions[query_start:query_end]
    answers = answers[query_start:query_end]
    devices = init_devices(device_data, aug_data, augment_model,
                           language="zh" if dataset_name == "smartbench" else None)
    # K = config['rank']['retrieval_K']
    K = k

    results = []
    aggregation_records = []
    for idx in range(len(questions)):
        print(f'\nInferencing {idx + 1} / {len(questions)} questions')

        print(f'Retrieving from devices...')
        documents = []
        for device in devices:
            documents.extend(device.retrieve(questions[idx], k=K))
        
        print(f'Ranking target docs...')
        if update_version and not documents:
            print('Updated library has no retrieved documents; using the base model.')
            doc_ids, doc_scores = [], []
        else:
            doc_ids, doc_scores = fedranking(questions[idx], documents, mask_by_doc, config, reranker)
        
        print(f'Selected doc cnt: {len(doc_ids)}')

        lora_paths = [lora_by_doc[str(doc_id)] for doc_id in doc_ids]
        mask_paths = [mask_by_doc[str(doc_id)] for doc_id in doc_ids]
        aggregation = {'query_index': query_start + idx, 'doc_ids': doc_ids}
        pred = inference_with_mask(questions[idx], doc_scores, base_model, lora_paths, mask_paths,
                                   tokenizer, generation_config,
                                   source_bits=[source_by_doc[str(doc)] for doc in doc_ids],
                                   corrections=corrections, reliability=reliability,
                                   aggregation_info=aggregation, correction_scale=correction_scale)
        aggregation_records.append(aggregation)

        # pred = inference(questions[idx], base_model, lora_paths, tokenizer, generation_config)

        results.append(pred)
        print(f'Question {idx + 1} get  answer: {pred}')
        print(f'Question {idx + 1} true answer: {answers[idx]}')
    
    from pathlib import Path
    import hashlib
    from src.runtime import new_run_id
    lambda_ol = config['rank']['lambda_ol']
    run_id = config.get("run_id") or new_run_id()
    setting = f'C={C}le={le}me={me}K={K}lamb={lambda_ol}lambda_l1={lambda_l1}'
    if correction_scale != 1.0:
        setting += f"_correction_scale={correction_scale!r}"
    relative = Path(dataset_split(config)) / dataset_name / dataset_type / config["project"]["name"] / model_name / setting / run_id
    result_dir = Path(config["paths"]["results_dir"]) / relative
    eval_dir = Path(config["paths"]["eval_dir"]) / relative
    result_dir.mkdir(parents=True, exist_ok=False)
    eval_dir.mkdir(parents=True, exist_ok=False)
    result_save_path = result_dir / "result.json"
    result_save_path.write_text(json.dumps(results, indent=4), encoding="utf-8")
    (result_dir / "aggregation.json").write_text(json.dumps(aggregation_records, indent=2), encoding="utf-8")
    input_names = ('version.json',) if update_version else (
        'aug.json', 'docs.json', 'devices.json', f'C={C}/clu.json'
    )
    provenance = {
        "correction_scale": correction_scale,
        "correction_checkpoint": config["online"]["correction_checkpoint"],
        "online_reliability_file": config["online"]["reliability_file"],
        "device_bits": config["offline"]["device_bits"],
        "lambda_reliability": float(config["train"].get("lambda_reliability", 0)),
        "reliability_file": config["train"].get("reliability_file"),
        "retrieval": "tfidf-char-1-2" if dataset_name == "smartbench" else "tfidf-word-default",
        "question_count": len(questions),
        "query_start": query_start, "query_end": query_end,
        "question_order_sha256": hashlib.sha256(json.dumps(questions, ensure_ascii=False).encode()).hexdigest(),
        "input_files": {
            name: {"path": str(Path(data_path) / name),
                   "sha256": hashlib.sha256((Path(data_path) / name).read_bytes()).hexdigest()}
            for name in input_names
        },
    }
    (result_dir / "input_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    config["outputs"] = {"predictions": str(result_save_path), "evaluation": str(eval_dir / "eval.json")}
    print(f"Predictions saved to {result_save_path}")

    # ## evaluation
    eval_result = []
    assert len(questions) == len(answers)
    assert len(questions) == len(results)
    for i in range(len(results)):
        eval_result.append((evaluator or evaluate)(results[i], answers[i]))
    avg = {k: sum(float(d[k]) for d in eval_result) / len(eval_result) for k in eval_result[0]}
    print(f'Eval avg: {avg}')
    eval_save_path = str(eval_dir / "eval.json")
    os.makedirs(os.path.dirname(eval_save_path), exist_ok=True)
    json.dump(avg, open(eval_save_path, 'w'), indent=4)
    print(f'Eval save to {eval_save_path}')
