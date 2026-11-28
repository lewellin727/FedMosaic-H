from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
import torch
import gc
import copy
from src.utils import *
from src.train import mask_lora_B
from peft.tuners.lora.layer import Linear as LoRALinear

def inference(question, base_model, lora_paths, tokenizer, generation_config, weights=None):
    model = base_model
    merge_cnt = len(lora_paths)
    for i in range(merge_cnt):
        lora_path = lora_paths[i]
        if i == 0:
            model = PeftModel.from_pretrained(
                model, 
                lora_path,
                adapter_name="0", 
                is_trainable=False
            )
        else:
            model.load_adapter(lora_path, adapter_name=f"{i}")
    if weights is None:
        weights = [1 / merge_cnt] * merge_cnt
    model.add_weighted_adapter(
        adapters=[str(i) for i in range(merge_cnt)], 
        weights=weights,
        adapter_name=f"merge", 
        combination_type="cat",
    )
    model.set_adapter(f"merge")

    prompt = USER_PROMPT_LORA.format(question=question, passages=None)
    with torch.no_grad():
        pred = model_generate(prompt, model, tokenizer, generation_config)

    for adapter_name in list(model.peft_config.keys()):
        model.delete_adapter(adapter_name)
    model = model.unload()
    if hasattr(model, "peft_config"):
        delattr(model, "peft_config")
    torch.cuda.empty_cache()
    gc.collect()

    return pred

def canonical_mask(mask):
    return {name.removeprefix('base_model.model.'): value for name, value in mask.items()}


def apply_correction_to_loras(model, masks, source_bits, weights, corrections, correction_scale=1.0):
    """Replace temporary B factors only; PEFT retains alpha/r scaling during cat."""
    from src.correction.operator import Adapter
    layers = {name.removeprefix('base_model.model.'): layer
              for name, layer in model.named_modules() if isinstance(layer, LoRALinear)}
    if set(layers) != set(corrections) or any(set(mask) != set(layers) for mask in masks):
        raise ValueError('LoRA, mask and correction target layers differ')
    with torch.no_grad():
        for name, layer in layers.items():
            adapters = [Adapter(layer.lora_A[str(i)].weight, layer.lora_B[str(i)].weight,
                                bits, layer.scaling[str(i)]) for i, bits in enumerate(source_bits)]
            correction = corrections[name]
            prepared, w = correction.prepare(adapters, weights)
            row_masks = [mask[name] for mask in masks]
            factors = correction.masked_corrected_factors(prepared, w, row_masks, correction_scale=correction_scale)
            for i, (factor, mask) in enumerate(zip(factors, row_masks)):
                count = mask.sum().item()
                scale = factor.shape[0] / count if count else 0.0
                layer.lora_B[str(i)].weight.copy_(factor * scale)


def inference_with_mask(question, doc_scores, base_model, lora_paths, mask_paths,
                        tokenizer, generation_config, *, source_bits=None,
                        corrections=None, reliability=None, aggregation_info=None, correction_scale=1.0, uniform_weights=False):
    import math
    correction_scale = float(correction_scale)
    if not math.isfinite(correction_scale) or correction_scale < 0:
        raise ValueError("correction_scale must be finite and nonnegative")
    if aggregation_info is not None:
        aggregation_info["correction_scale"] = correction_scale
        aggregation_info["uniform_weights"] = uniform_weights
    from src.correction.reliability import reliability_weights
    if not (len(lora_paths) == len(mask_paths) == len(doc_scores)):
        raise ValueError('One LoRA, mask and score are required per selected document')
    prompt = USER_PROMPT_LORA.format(question=question, passages=None)
    if not lora_paths:
        if aggregation_info is not None:
            aggregation_info.update(weights=[], reliability=[], source_bits=[])
        with torch.no_grad():
            return model_generate(prompt, base_model, tokenizer, generation_config)
    raw_masks = [load_bitpacked_mask(path) for path in mask_paths]
    masks = [canonical_mask(mask) for mask in raw_masks]
    if uniform_weights:
        weights, rhos = [1.0 / len(lora_paths)] * len(lora_paths), []
    elif corrections is not None:
        weights, rhos = reliability_weights(doc_scores, masks, source_bits, reliability)
    else:
        weights, rhos = doc_scores, []
    if aggregation_info is not None:
        aggregation_info.update(weights=weights, reliability=rhos, source_bits=source_bits)
    model = base_model
    loaded = {}
    try:
        for i, path in enumerate(lora_paths):
            key = str(path)
            if i == 0:
                model = PeftModel.from_pretrained(model, path, adapter_name='0', is_trainable=False)
            elif key in loaded:
                original = loaded[key]
                model.add_adapter(str(i), copy.deepcopy(model.peft_config[original]))
                set_peft_model_state_dict(model, get_peft_model_state_dict(model, adapter_name=original),
                                         adapter_name=str(i))
            else:
                model.load_adapter(path, adapter_name=str(i), is_trainable=False)
            loaded.setdefault(key, str(i))
        if corrections is not None:
            apply_correction_to_loras(model, masks, source_bits, weights, corrections, correction_scale)
        else:
            for i, mask in enumerate(raw_masks):
                model.set_adapter(str(i))
                apply_mask_to_lora(model, mask)
        model.add_weighted_adapter(adapters=[str(i) for i in range(len(lora_paths))],
                                   weights=weights, adapter_name='merge', combination_type='cat')
        model.set_adapter('merge')
        model.eval()
        with torch.no_grad():
            return model_generate(prompt, model, tokenizer, generation_config)
    finally:
        if isinstance(model, PeftModel):
            restored = model.unload()
            if hasattr(restored, 'peft_config'):
                delattr(restored, 'peft_config')
        del model
        torch.cuda.empty_cache()
        gc.collect()


def apply_mask_to_lora(base_model, mask_dict):
    """Mask the active adapter's in-memory B before PEFT cat reads its factors.

    Call once per freshly loaded adapter. Original checkpoint files and the
    frozen base weights are unchanged.
    """
    with torch.no_grad():
        for name, module in base_model.named_modules():
            if isinstance(module, LoRALinear):
                mask = mask_dict[name]
                for adapter in module.active_adapters:
                    B = module.lora_B[adapter].weight
                    B.copy_(mask_lora_B(B, mask))
