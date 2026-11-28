# FedMosaic-H: Federated Retrieval-Augmented Generation across Heterogeneous Devices

Implementation of **Federated Retrieval-Augmented Generation across Heterogeneous Devices**, extending [FedMosaic (SIGIR 2026)](https://github.com/lewellin727/FedMosaic).

## Overview

FedMosaic-H answers queries using knowledge distributed across heterogeneous devices while keeping source documents local.

- **Compositional Adapter Correction** aligns adapter combinations and estimates row-wise reliability.
- **Multi-Document Parametric Adapters** share LoRA parameters across documents with document-specific masks and support incremental updates.
- **Selective Adapter Aggregation** combines selected updates using relevance, mask overlap, and reliability.

<p align="center">
  <img src="figs/overview.png" alt="FedMosaic-H overview" width="100%">
  <br>
  <em>Overview of FedMosaic-H.</em>
</p>

## Repository Structure

```text
FedMosaic-H/
├── main.py                 # Unified entry point
├── config.yaml             # Paths and hyperparameters
├── requirements.txt
├── src/
│   ├── correction/         # Public adapters, correction, reliability
│   ├── quant/              # GPTQ model preparation and loading
│   ├── cluster.py          # Document clustering
│   ├── train.py            # Adapter and mask training
│   ├── offline.py          # Device preparation
│   ├── online.py           # Federated QA and evaluation
│   ├── device.py           # Retrieval and selection
│   ├── rag.py              # Adapter composition and generation
│   └── update.py           # Incremental knowledge updates
├── scripts/run.sh
└── figs/
```

## Installation

Use Linux, Python 3.10, and CUDA-compatible PyTorch. Versions follow the development environment; a clean installation is not yet verified.

```bash
conda create -n fedmosaic-h python=3.10
conda activate fedmosaic-h
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation gptqmodel==4.2.5
```

GPTQModel requires a compatible CUDA build environment.

## Data and Configuration

Experiments use LLaMA3.2-1B-Instruct with HotpotQA, 2WikiMultihopQA, PopQA, ComplexWebQuestions, and SmartBench. The prepared test data are included in [dataset.tar.gz](dataset.tar.gz). Correction training data and pretrained artifacts are not included.

Verify and extract the prepared archive at the repository root:

```bash
sha256sum -c dataset.tar.gz.sha256
tar -xzf dataset.tar.gz
```

The archive contains `datasets/test/<dataset>/<subset>/` for 10 subsets (2,779 queries), each with `docs.json`, `aug.json`, and `devices.json`. The 2WQA Bridge directory is named `bridge_comparison`. See [dataset-manifest.json](dataset-manifest.json) for counts and file hashes. Original incomplete augmentation records are retained and handled by the existing filtering code. Server correction training requires separate public training data; device workflows require correction and reliability artifacts.

Set resource paths in [config.yaml](config.yaml):

| Fields | Resources |
| --- | --- |
| `models`, `quant.base_model_path` | Original LLM checkpoint. |
| `quant.model_paths` | 2/3/4/8-bit GPTQ checkpoints and quantization manifests. |
| `paths.dataset_dir` | Prepared datasets. |
| `rank.rank_model_path` | Shared reranker. |
| `prep_dataset.split.split_model_path` | Embedding model. |
| `train.save_dir` | Adapter and mask output directory. |
| `correction.public_lora.index_file` | Prepared public adapter index. |
| `online.correction_checkpoint`, `correction.reliability.checkpoint` | Trained correction checkpoint. |
| `train.reliability_file`, `online.reliability_file` | Estimated reliability vectors. |

Run commands from the repository root. Configure available GPUs before training. Existing checkpoints may embed absolute paths that must match their resources. Defaults are not the final per-subset paper configurations.

Optional GPTQ preparation, after supplying `quant.calibration.source`:

```bash
python -m src.quant --config config.yaml --action prepare
python -m src.quant --config config.yaml --action quantize --bits 2 3 4 8 --device cuda:0
```

## Running FedMosaic-H

### 1. Server Preparation

Train public adapters, correction factors, and reliability estimates using public HQA/2WQA training data:

```bash
python main.py --mode correction_prepare_lora --run-id public-lora
python main.py --mode correction_train --run-id correction
python main.py --mode correction_reliability --run-id correction
```

The supplied config connects `artifacts/correction/runs/public-lora/index.json` to the correction outputs under `artifacts/correction/runs/correction/{uv,reliability}/`. Update these paths when changing run IDs. Use fresh IDs for new runs; `--resume` resumes correction training.

### 2. Device Offline Training

Train cluster adapters and document masks on the configured device backbones:

```bash
python main.py --mode validate --dataset hotpotqa --type bridge
python main.py --mode offline --dataset hotpotqa --type bridge --run-id hqa-bridge-offline
```

### 3. Online QA

Retrieve documents, compose their adapters, and generate answers:

```bash
python main.py --mode online --dataset hotpotqa --type bridge --k 5 --run-id hqa-bridge-online
```

Use `--correction-scale` to adjust correction strength. SmartBench uses `--dataset smartbench --type document` or `--type personal`. Outputs are saved to the configured results, evaluation, and log directories.

### 4. Incremental Updates

Supply a JSON list with `operation` (`insert`, `delete`, `modify`), `device`, and `id`. Insertions/modifications also require `passage` and `augmentation` in the format validated by [src/update.py](src/update.py).

```bash
python main.py --mode update --dataset hotpotqa --type bridge \
  --update-file updates.json --update-id revision-1 --update-epsilon 0.2
```

Updated adapters and masks are stored separately. Pass the resulting directory with `--update-version` for subsequent inference or updates. See `python main.py --help` for all options.

## Acknowledgements

We build on [FedMosaic](https://github.com/lewellin727/FedMosaic), [PRAG](https://github.com/oneal2000/prag), and the GPTQ ecosystem, and thank their authors for releasing code and resources.
