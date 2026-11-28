"""Lightweight quantization config, manifests and atomic JSON writes."""
import copy
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_BITS = (2, 3, 4, 8)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(path):
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def load_config(path=None, config=None):
    path = resolve(path or ROOT / "config.yaml")
    full = yaml.safe_load(path.read_text()) if config is None else config
    config = copy.deepcopy(full["quant"])
    if config["backend"] != "gptqmodel" or config["algorithm"] != "gptq":
        raise ValueError("This pipeline uses GPTQModel's standard GPTQ algorithm")
    if config["compute_dtype"] != "bfloat16" or config["runtime_backend"] != "torch":
        raise ValueError("This pipeline fixes bfloat16 computation and the trainable Torch backend")
    if config["group_size"] != 128:
        raise ValueError("This frozen four-bitwidth experiment uses group_size=128")
    if sorted(config["bits"]) != list(SUPPORTED_BITS):
        raise ValueError("The registered bitwidths must be 2,3,4,8")
    config["model_paths"] = {int(k): str(resolve(v)) for k, v in config["model_paths"].items()}
    return config, path


def tokenizer_fingerprint(base):
    base = Path(base)
    return {name: sha256(base / name) for name in
            ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
            if (base / name).is_file()}


def check_bits(bits):
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}")
    return bits


def checkpoint_manifest(config, bits):
    path = Path(config["model_paths"][check_bits(bits)])
    manifest = path / "quantization_manifest.json"
    if not manifest.is_file():
        return {"ready": False, "path": str(path), "reason": "not_generated"}
    data = read_json(manifest)
    if data.get("status") != "completed" or data.get("bits") != bits:
        return {"ready": False, "path": str(path), "reason": "incomplete_or_wrong_bitwidth"}
    files = data.get("checkpoint_sha256", {})
    if not files or not all((path / name).is_file() for name in files):
        return {"ready": False, "path": str(path), "reason": "checkpoint_files_missing"}
    return {"ready": True, "path": str(path), "bits": bits}
