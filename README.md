# FedMosaic-H: Federated Retrieval-Augmented Generation across Heterogeneous Devices

This repository contains the implementation of our paper:

> **Federated Retrieval-Augmented Generation across Heterogeneous Devices**

FedMosaic-H is the journal extension of [FedMosaic (SIGIR 2026)](https://github.com/lewellin727/FedMosaic).

## Overview

Retrieval-Augmented Generation (RAG) typically assumes access to a centralized document corpus. **Federated RAG** instead answers queries using knowledge distributed across devices while keeping source documents local. FedMosaic-H follows the **parametric RAG** approach, encoding documents into lightweight adapters for server-side knowledge composition.

<p align="center">
  <img src="figs/architecture.png" alt="In-context and parametric integration in federated RAG" width="80%">
  <br>
  <em>In-context and parametric integration in federated RAG.</em>
</p>

Heterogeneous device backbones introduce incompatible adapter updates, while per-document adapters incur storage and communication costs. FedMosaic-H addresses these challenges with three components:

- **Compositional Adapter Correction.** The server learns correction factors for adapter combinations and estimates row-wise reliability to guide mask training and aggregation.
- **Multi-Document Parametric Adapters.** Each device shares one adapter across related documents and learns document-specific masks. Incremental updates retrain affected adapters and masks as local documents change.
- **Selective Adapter Aggregation.** The server selects documents using relevance and mask overlap, corrects their masked updates, and aggregates them using relevance and reliability weights.

<p align="center">
  <img src="figs/overview.png" alt="FedMosaic-H server and device workflow" width="100%">
  <br>
  <em>Server preparation, device training, and online knowledge composition.</em>
</p>

## Repository Structure

```text
FedMosaic-H/
├── main.py                 # Unified entry point
├── config.yaml             # Hyperparameters and resource paths
├── requirements.txt
├── src/
│   ├── correction/         # Public adapters, correction training, reliability
│   ├── quant/              # GPTQ checkpoint preparation and loading
│   ├── cluster.py          # Balanced document clustering
│   ├── train.py            # LoRA adapter and document mask training
│   ├── offline.py          # Device-side preparation
│   ├── online.py           # Federated query processing
│   ├── device.py           # Local retrieval, ranking, and selection
│   ├── rag.py              # Masked adapter correction and inference
│   ├── update.py           # Versioned incremental knowledge updates
│   ├── data.py             # Prepared dataset loading
│   ├── evaluation.py       # Answer quality metrics
│   ├── runtime.py          # Configuration and logging
│   └── utils.py            # Models, prompts, and adapter paths
├── scripts/run.sh
└── figs/                   # Architecture and workflow figures
```

## Installation

Training targets Linux with CUDA and Python 3.10. Dependency versions are taken from the development environment; a clean installation has not yet been validated.

```bash
conda create -n fedmosaic-h python=3.10
conda activate fedmosaic-h
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation gptqmodel==4.2.5
```

GPTQModel may require a compatible CUDA build toolchain. The loader checks version 4.2.5. The application does not automatically download resources.

## Dataset and Model Resources

The prepared dataset archive and pretrained artifact links are pending. This repository currently contains code only. Once `dataset.tar.gz` is provided, extract it at the repository root:

```bash
tar -xzf dataset.tar.gz
```

Expected layout: `datasets/<train|test>/<dataset>/<subset>/`, containing `docs.json`, `aug.json`, and `devices.json` for device workflows. `src/data.py` defines and validates this format. Canonical documents use `id` and `passage`; QA records include passages and document augmentations; device mappings partition document IDs. Correction uses public training data, while device evaluation uses the test split. Dataset preparation scripts are not bundled.

## Configuration

Before running, edit [config.yaml](config.yaml) to match your environment:

| Field | Meaning |
| --- | --- |
| `models` | Original local LLM checkpoint paths. |
| `quant.model_paths` | GPTQ checkpoints for 2-, 3-, 4-, and 8-bit device models. |
| `paths.dataset_dir` | Root of the prepared train/test data. |
| `rank.rank_model_path` | Shared `bge-reranker-v2-m3` model. |
| `prep_dataset.split.split_model_path` | Sentence embedding model resource path. |
| `train.save_dir` | Device adapter and mask storage. |
| `correction.public_lora.index_file` | Index produced by public adapter preparation. |
| `online.correction_checkpoint` | Learned U/V correction checkpoint. |
| `train.reliability_file`, `online.reliability_file` | Row-wise reliability used in training and aggregation. |

Quantized checkpoints require the manifests expected by [src/quant](src/quant).

Release paths use `models/`, `datasets/`, and `artifacts/`. Run commands from the repository root or supply absolute paths. External checkpoints can contain absolute paths and validation metadata; copying a checkpoint alone does not relocate its dependencies.

To create quantized checkpoints, provide the WikiText source at `quant.calibration.source`:

```bash
python -m src.quant --config config.yaml --action prepare
python -m src.quant --config config.yaml --action quantize --bits 2 3 4 8 --device cuda:0
```

## Running FedMosaic-H

These commands use current defaults. They do not imply that a single configuration reproduces all main-table subsets. Dataset-specific paper configurations remain to be reconciled with source run records.

### Stage 1, Server Preparation: correction and reliability

Set the available GPUs in `correction.public_lora` before preparation. The inherited config lists four GPUs. Preparation uses public HQA/2WQA training data.

```bash
python main.py --mode correction_prepare_lora --run-id public-lora
python main.py --mode correction_train --run-id correction
python main.py --mode correction_reliability --run-id correction
```

The configured index is `artifacts/correction/runs/public-lora/index.json`. Training writes `artifacts/correction/runs/correction/uv/`; reliability estimation writes `artifacts/correction/runs/correction/reliability/`. The config connects these paths. When changing run IDs, update checkpoint and reliability paths accordingly. Use fresh run IDs for repeated training. `--resume` accepts a correction checkpoint, and `--preparation-dir` continues an existing public adapter preparation.

### Stage 2, Device Offline: adapters and masks

```bash
python main.py --mode validate --dataset hotpotqa --type bridge
python main.py --mode offline --dataset hotpotqa --type bridge --run-id hqa-bridge-offline
```

The default federation has eight logical devices, with two devices per source precision. Offline processing trains cluster adapters and document masks on quantized backbones using the prepared reliability vectors.

### Stage 3, Online: retrieval, composition, and generation

```bash
python main.py --mode online --dataset hotpotqa --type bridge --k 5 --run-id hqa-bridge-online
```

The server selects candidates, corrects masked adapters, and generates answers using the original model. `--correction-scale` overrides online correction strength. Predictions, evaluation summaries, and logs are saved to configured directories and excluded from Git.

SmartBench uses `--dataset smartbench --type document` or `--type personal`. Configure each subset's parameters before running.

### Incremental Knowledge Updates

Provide a JSON list of operations. Each has `operation` (`insert`, `delete`, or `modify`), `device`, and `id`. Insertions/modifications also require `passage` and `augmentation`, with `<augment_model>_rewrite` and a nonempty `<augment_model>_qa` list of `question`/`answer` pairs. See `src/update.py` for validation.

```bash
python main.py --mode update --dataset hotpotqa --type bridge \
  --update-file updates.json --update-id revision-1 --update-epsilon 0.2
```

Use a new update ID. Updated adapters and masks go into a separate version directory; original resources remain available. Pass the resulting directory with `--update-version` for online inference or the next update. Normal offline/online operation does not require update arguments.

## Real-Device Deployment

See [FedMosaic_case_study](https://github.com/lewellin727/FedMosaic_case_study) for Jetson, Pixel, and Windows deployment. Availability follows that repository's access settings.

## Release status

Core algorithms are copied from the development implementation. Release changes only affect the CLI, resource configuration, historical storage-path helpers, dependencies, and documentation. No training or inference was rerun. Baselines, micro-benchmark launchers, historical results, and data preparation scripts are not included.

## Models and Datasets

The paper evaluates **LLaMA3.2-1B-Instruct** on **HotpotQA**, **2WikiMultihopQA**, **PopQA**, **ComplexWebQuestions**, and **SmartBench**. The main federation uses eight logical devices, with two devices assigned to each source precision and an FP32 server model.

| Option | Meaning |
| --- | --- |
| `--dataset`, `--type` | Dataset and subset to process. |
| `--k` | Number of documents retrieved locally. |
| `--correction-scale` | Online correction strength, default from config. |
| `--run-id` | Name for a new run and its logs. |
| `--update-version` | Prepared update version for inference or a subsequent update. |

The CLI retains the 8B model option, but its checkpoint must be supplied separately. See `python main.py --help` for all options.

## Acknowledgements

This implementation builds on [FedMosaic](https://github.com/lewellin727/FedMosaic), [PRAG](https://github.com/oneal2000/prag), and the GPTQ ecosystem. We thank the authors and maintainers for their open-source contributions.
