# GPTQ quantization for FedMosaic+

This module prepares and generates **2-, 3-, 4-, and 8-bit** weight-only GPTQ models from the same local Llama-3.2-1B-Instruct checkpoint.

## Current status

All four real checkpoints were generated and validated on GPU 4 on 2026-09-07. Reloaded forward passes were finite; a LoRA backward pass passed for every model with FP32 adapter parameters and BF16 autocast. No optimizer step was performed. The original fedmosaic environment was not modified; operations used fedmosaic-quant with optimum 1.27.0.

## Version and backend

- GPTQModel 4.2.5 is pinned; its source requirements accept PyTorch 2.8 and Transformers 4.57.1.
- Keep PyTorch 2.8.0, Transformers 4.57.1, PEFT 0.17.0 and NumPy 2.2.6.
- Use the library's TorchQuantLinear backend for all four bitwidths. The pinned source declares support for 2/3/4/8 bits and training.
- Fixed quantization settings: group_size=128, sym=true, desc_act=true, standard GPTQ (v2=false), no rotations, no group-aware variant, no lm_head quantization, damp_percent=0.05 with automatic damping increments disabled.
- Quantization/reload computation uses BF16. LoRA validation parameters are explicitly FP32.
- This version combination passed real quantization, save/reload and one LoRA backward pass for all four bitwidths. This is a compatibility check, not a downstream accuracy evaluation.

Official sources:
- https://github.com/ModelCloud/GPTQModel/releases/tag/v4.2.5
- https://raw.githubusercontent.com/ModelCloud/GPTQModel/v4.2.5/requirements.txt
- https://raw.githubusercontent.com/ModelCloud/GPTQModel/v4.2.5/setup.py
- https://raw.githubusercontent.com/ModelCloud/GPTQModel/v4.2.5/gptqmodel/nn_modules/qlinear/torch.py

## Installation by the user

Cloning the GPTQModel Git repository is not required. The following creates a separate copy of the existing conda environment, then installs the release package.

```bash
cd '/home/liangzhilin/workspace/FedMosaic+'
conda create -n fedmosaic-quant --clone fedmosaic
conda activate fedmosaic-quant

BUILD_CUDA_EXT=0 TORCH_VERSION=2.8.0 CUDA_VERSION=12.8 \
  python -m pip install --no-build-isolation \
  -c src/quant/constraints.txt -r src/quant/requirements.txt

python -c "import gptqmodel, torch, transformers; print(gptqmodel.__version__, torch.__version__, transformers.__version__)"
```

The server currently has no nvcc in PATH. BUILD_CUDA_EXT=0 skips GPTQModel's custom CUDA-extension build. The selected Torch backend can use the CUDA runtime already provided by PyTorch. The user installed the dependencies and this environment was used successfully. optimum==1.27.0 is additionally required for PEFT integration; it is now included in requirements.txt.

## Configuration

The root config.yaml quant section contains the input model, bitwidth list, selected_bits, calibration recipe and model_paths.

Planned output paths are:
- /data1/liangzhilin/FedMosaic+/quantized/gptq/2bit-g128
- /data1/liangzhilin/FedMosaic+/quantized/gptq/3bit-g128
- /data1/liangzhilin/FedMosaic+/quantized/gptq/4bit-g128
- /data1/liangzhilin/FedMosaic+/quantized/gptq/8bit-g128

Small calibration files remain under /home/liangzhilin/workspace/FedMosaic+/datasets/quant_calibration/wikitext103-v1. Large checkpoints go under /data1.

## Calibration

Existing source: ref/FedMosaic_raw/attack/Data/wikitext-103/wiki.train.tokens.

The pipeline samples 4096 text lines of at least 200 characters with a fixed reservoir seed, concatenates them in source order, tokenizes with the original model tokenizer, and chooses 256 non-overlapping blocks of 1024 tokens. One separate block is retained for finite-logit and gradient smoke checks.

All four bitwidths use the same frozen token IDs. The source, tokenizer and generated files are hashed. No motivation questions or augmentations are used to construct the calibration input; shared encyclopedia facts between corpora are not ruled out.

The prepared files include calibration.json, validation.json, source_lines.json and manifest.json. An existing calibration directory is verified and reused; a changed recipe requires a new output directory.

```bash
python -m src.quant --action prepare
python -m src.quant --action check
```

## Generate after the GPU is designated

For physical GPU N, set CUDA_VISIBLE_DEVICES=N; cuda:0 then refers to that selected GPU. Do not run before the intended GPU is assigned.

```bash
CUDA_VISIBLE_DEVICES=N python -u -m src.quant \
  --action quantize --bits 2 3 4 8 --device cuda:0
```

Replace N with the assigned numeric GPU ID. The four models are generated sequentially. Single-bit runs are also supported, for example --bits 4.

Each model is saved first to a .building sibling directory. The pipeline checks saved bitwidth/group size, reloads with the Torch backend, checks finite logits and performs one LoRA backward pass with FP32 adapter parameters. It performs zero optimizer steps and does not save the temporary validation adapter. After validation, checkpoint file hashes are recorded and the directory is renamed to its final path. Failed staging directories remain marked failed; existing outputs are never overwritten.

Readable logs are written live under logs/quant/<timestamp>/console.log. Necessary run state is saved under results/quant/<timestamp>/run.json. Model manifests include the base checkpoint hashes, frozen calibration hash, quantization configuration, package version, validation results and checkpoint hashes.

## Reload and validation

```bash
CUDA_VISIBLE_DEVICES=N python -u -m src.quant \
  --action validate --bits 2 3 4 8 --device cuda:0
```

Application code may load the checkpoint selected by quant.selected_bits:

```python
from src.quant import load_quantized_model

model, tokenizer = load_quantized_model(
    config_path="/home/liangzhilin/workspace/FedMosaic+/config.yaml",
    device="cuda:0",
    for_training=True,
)
```

An explicit bits=2/3/4/8 argument can override selected_bits. The returned model is a frozen low-bit base prepared for PEFT; the caller subsequently creates its FP32 LoRA.

The motivation experiment currently has a bitsandbytes-specific loader. Its integration with this shared GPTQ loader, including 2- and 3-bit result labels, is a subsequent step; it was not changed while preparing model generation.

## Preparation validation

- Frozen 256×1024 calibration blocks and separate held-out block checked.
- File and tokenizer hashes checked.
- Four-bitwidth scheduling, common calibration, staging promotion, failure records and refusal to overwrite checked with temporary mock models.
- Temporary mock files removed; no real model output created.
- Record: logs/quant/preparation_validation.json.

Real generation and reload/backward compatibility are now verified. Downstream accuracy and full motivation training remain untested.


## Completed models, 2026-09-07

All final model_paths in config.yaml now exist. Each has 112 quantized linear modules, finite reloaded logits and successful LoRA backward gradients. The four checkpoints have identical base-weight and calibration hashes. Full audit: logs/quant/completed_models_20260907.json.

The original 2-bit run reached the PEFT check before discovering the missing optimum dependency. Its completed weights were preserved. After the user installed optimum 1.27.0, all four models were validated without re-quantizing the saved weights. A resume path is available:

```bash
CUDA_VISIBLE_DEVICES=N python -m src.quant --action finalize --bits 2 3 4 8 --device cuda:0
```

Use finalize only for existing .building checkpoints marked quantized_pending_validation. Normal quantize performs validation immediately; --defer-validation explicitly saves pending weights when validation must be performed later. Existing final directories remain protected from overwrite.

Validation computation uses BF16 autocast while LoRA parameter storage is FP32, matching the intended training setup. The one-block smoke loss is not an experiment metric. GPU 4 was released after completion. No motivation adapter training was started.
