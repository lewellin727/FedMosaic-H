"""Public loader selected by the root config's quant.selected_bits."""
from .common import checkpoint_manifest, load_config


def load_quantized_model(config_path=None, bits=None, device="cuda:0", for_training=False, config=None):
    config, _ = load_config(config_path, config=config)
    bits = config["selected_bits"] if bits is None else bits
    status = checkpoint_manifest(config, bits)
    if not status["ready"]:
        raise ValueError(status)
    from .backend import load_model
    from transformers import AutoTokenizer
    wrapped, model, _ = load_model(config, bits, device)
    tokenizer = AutoTokenizer.from_pretrained(config["base_model_path"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if for_training:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    return model, tokenizer
