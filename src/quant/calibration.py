"""Freeze identical token blocks from existing WikiText for every bitwidth."""
import random
from pathlib import Path
from .common import ROOT, read_json, resolve, sha256, tokenizer_fingerprint, write_json


def prepare(config):
    cfg = config["calibration"]
    output = resolve(cfg["output_dir"])
    if output.exists():
        return load(config)[1]
    source = resolve(cfg["source"])
    if not source.is_file():
        raise FileNotFoundError(source)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["base_model_path"], local_files_only=True)
    rng = random.Random(cfg["seed"])
    reservoir = []
    eligible = 0
    # Uniformly sample long text lines from the entire training split, without loading it all.
    with source.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            text = line.strip()
            if len(text) < cfg["min_characters"]:
                continue
            eligible += 1
            item = {"line": line_no, "text": text}
            if len(reservoir) < cfg["reservoir_size"]:
                reservoir.append(item)
            else:
                choice = rng.randrange(eligible)
                if choice < len(reservoir):
                    reservoir[choice] = item
    reservoir.sort(key=lambda item: item["line"])
    text = "\n\n".join(item["text"] for item in reservoir)
    ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    length = cfg["sequence_length"]
    starts = list(range(0, len(ids) - length + 1, length))
    needed = cfg["samples"] + cfg["validation_samples"]
    if len(starts) < needed:
        raise ValueError(f"Only {len(starts)} token blocks; need {needed}. No shortened fallback is used.")
    chosen = random.Random(cfg["seed"]).sample(starts, needed)
    blocks = [{"input_ids": ids[start:start+length], "attention_mask": [1]*length}
              for start in chosen]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "calibration.json", blocks[:cfg["samples"]])
    write_json(output / "validation.json", blocks[cfg["samples"]:])
    write_json(output / "source_lines.json", reservoir)
    manifest = {
        "source": str(source), "source_sha256": sha256(source), "recipe": cfg,
        "tokenizer_sha256": tokenizer_fingerprint(config["base_model_path"]),
        "eligible_source_lines": eligible, "selected_source_lines": len(reservoir),
        "block_start_offsets": chosen, "concatenated_token_count": len(ids),
        "calibration_samples": cfg["samples"], "validation_samples": cfg["validation_samples"],
        "sequence_length": length,
        "files": {name: sha256(output/name) for name in
                  ["calibration.json", "validation.json", "source_lines.json"]},
        "note": "Independent WikiText training text; no motivation questions or augmentations used as input.",
    }
    write_json(output / "manifest.json", manifest)
    print(f"Calibration ready: {cfg['samples']} x {length} tokens; {cfg['validation_samples']} held-out blocks.")
    return manifest


def load(config):
    folder = resolve(config["calibration"]["output_dir"])
    manifest = read_json(folder / "manifest.json")
    if manifest["recipe"] != config["calibration"]:
        raise ValueError("Calibration recipe changed; use a separate dataset version")
    if manifest["tokenizer_sha256"] != tokenizer_fingerprint(config["base_model_path"]):
        raise ValueError("Tokenizer differs from the frozen calibration tokenizer")
    for name, expected in manifest["files"].items():
        if sha256(folder/name) != expected:
            raise ValueError(f"Calibration file changed: {name}")
    rows = read_json(folder / "calibration.json")
    if len(rows) != config["calibration"]["samples"] or any(
            len(r["input_ids"]) != config["calibration"]["sequence_length"] for r in rows):
        raise ValueError("Calibration block shape differs")
    return rows, manifest
