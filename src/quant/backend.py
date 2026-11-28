"""GPTQModel 4.2.5 backend; import only for actual model operations."""
import gc
import importlib.metadata
from pathlib import Path

from .common import check_bits, read_json


def require_backend(config):
    from packaging.version import Version
    version = importlib.metadata.version("gptqmodel")
    if Version(version).base_version != config["gptqmodel_version"]:
        raise RuntimeError(f"Expected GPTQModel {config['gptqmodel_version']}, found {version}")
    import torch
    from gptqmodel import GPTQModel, QuantizeConfig, BACKEND
    return torch, GPTQModel, QuantizeConfig, BACKEND



def require_training_dependencies():
    from peft.import_utils import is_gptqmodel_available
    if not is_gptqmodel_available():
        raise ImportError("GPTQModel/optimum PEFT integration is unavailable")


def quantize(config, bits, rows, output_dir, device):
    torch, GPTQModel, QuantizeConfig, BACKEND = require_backend(config)
    # Explicit settings avoid bit-dependent defaults or algorithm substitutions.
    qconfig = QuantizeConfig(
        bits=check_bits(bits), group_size=config["group_size"],
        desc_act=config["desc_act"], sym=config["sym"], true_sequential=True,
        damp_percent=config["damp_percent"], damp_auto_increment=0.0,
        act_group_aware=False, v2=False, rotation=None, lm_head=False,
        parallel_packing=False, device=device)
    model = GPTQModel.load(config["base_model_path"], qconfig,
                           torch_dtype=torch.bfloat16, trust_remote_code=False,
                           local_files_only=True, attn_implementation="eager")
    model.quantize(rows, batch_size=1, backend=BACKEND.TORCH,
                   calibration_enable_gpu_cache=False, auto_gc=True)
    model.save(str(output_dir))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["base_model_path"], local_files_only=True)
    tokenizer.save_pretrained(str(output_dir))


def load_model(config, bits, device, path=None):
    torch, GPTQModel, _, BACKEND = require_backend(config)
    path = str(path or config["model_paths"][check_bits(bits)])
    wrapped = GPTQModel.load(path, backend=BACKEND.TORCH, device=device,
                             torch_dtype=torch.bfloat16, trust_remote_code=False,
                             local_files_only=True, attn_implementation="eager")
    model = wrapped.model
    modules = [(name, layer) for name, layer in model.named_modules()
               if hasattr(layer, "qweight") and hasattr(layer, "bits")]
    if not modules or any(layer.bits != bits for _, layer in modules):
        raise ValueError(f"Loaded quantized modules do not uniformly use {bits} bits")
    return wrapped, model, modules


def smoke_test(config, bits, path, validation_rows, device):
    require_training_dependencies()
    torch, _, _, _ = require_backend(config)
    wrapped, model, modules = load_model(config, bits, device, path=path)
    ids = torch.tensor([validation_rows[0]["input_ids"][:64]], device=device)
    model.eval()
    with torch.no_grad():
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids))
        if not torch.isfinite(output.logits).all():
            raise ValueError("Non-finite logits after saved checkpoint reload")
    del output
    # One backward pass checks LoRA compatibility; no optimizer step and no adapter is saved.
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=32, target_modules=["down_proj", "gate_proj", "up_proj"],
        lora_dropout=0, task_type=TaskType.CAUSAL_LM, inference_mode=False))
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.train()
    with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids)
    if not torch.isfinite(result.loss):
        raise ValueError("Non-finite LoRA smoke loss")
    result.loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g) for g in grads):
        raise ValueError("LoRA backward pass produced no finite nonzero gradients")
    report = {
        "quantized_linear_count": len(modules), "bits": bits,
        "reload_forward_finite": True, "lora_backward_finite": True,
        "lora_parameter_dtypes": sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
        "validation_tokens": int(ids.numel()), "loss": float(result.loss.detach().cpu()),
        "validation_autocast": "bfloat16",
        "optimizer_steps": 0, "checkpoint_modified_by_smoke_test": False,
        "backend": "GPTQModel TorchQuantLinear",
    }
    del result, grads, ids, modules, model, wrapped
    gc.collect()
    torch.cuda.empty_cache()
    return report
