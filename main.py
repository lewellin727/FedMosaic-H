"""FedMosaic-H entrypoint for correction, offline training, online QA, and updates."""
import argparse
import math
import os
from pathlib import Path
from src.runtime import PROJECT_ROOT, load_config, run_record


def main():
    parser = argparse.ArgumentParser(description="FedMosaic-H")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--run-id", default=None, help="Unique label; defaults to a UTC timestamp")
    parser.add_argument("--model_name", "--model-name", default="llama3.2-1b-instruct",
                        choices=["llama3.2-1b-instruct", "llama3-8b-instruct"])
    parser.add_argument("--dataset", default="hotpotqa",
                        choices=["hotpotqa", "popqa", "2wikimultihopqa", "complexwebquestions", "privacyqa", "homebench", "smartbench"])
    parser.add_argument("--type", default="bridge")
    parser.add_argument("--mode", default="validate", choices=["validate", "offline", "online", "update", "correction_prepare_lora", "correction_train", "correction_reliability"])
    parser.add_argument("--update-file", default=None, help="JSON document operations for update mode")
    parser.add_argument("--update-id", default=None, help="New immutable update version name")
    parser.add_argument("--update-epsilon", type=float, default=None, help="Average clustering error tolerance")
    parser.add_argument("--update-version", default=None,
                        help="Existing version directory for online inference or the next update")
    parser.add_argument("--preparation-dir", default=None, help="Existing public LoRA preparation directory to continue")
    parser.add_argument("--plan-only", action="store_true", help="Prepare public LoRA task plan without GPU training")
    parser.add_argument("--resume", default=None, help="Trusted correction checkpoint.pt to resume")
    parser.add_argument("--split", choices=["train", "test"], default=None)
    parser.add_argument("--correction-scale", type=float, default=None,
                        help="Online U/V correction strength; default from config (1.0)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--augment_model", "--augment-model", default="llama3.2-1b-instruct")
    parser.add_argument("--gpu", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "update" and any(value is None for value in
                                     (args.update_file, args.update_id, args.update_epsilon)):
        parser.error("update requires --update-file, --update-id and --update-epsilon")
    if args.update_version and args.mode not in ("update", "online"):
        parser.error("--update-version is supported by update and online modes")
    config = load_config(args.config)
    if args.correction_scale is not None:
        if args.mode != "online":
            parser.error("--correction-scale applies to --mode online")
        if not math.isfinite(args.correction_scale) or args.correction_scale < 0:
            parser.error("--correction-scale must be finite and nonnegative")
        config.setdefault("online", {})["correction_scale"] = args.correction_scale
    if args.split is not None:
        config.setdefault("data", {})["split"] = args.split
    if args.mode == "validate":
        from src.data import load_dataset
        import json
        data = load_dataset(config, args.dataset, args.type, require_devices=config.get("data", {}).get("split", "test") == "test")
        print(json.dumps(data.summary(args.augment_model), indent=2))
        return
    cache = Path(config["paths"]["cache_dir"])
    for key, subdir in (("HF_HOME", "huggingface"), ("HF_DATASETS_CACHE", "datasets"), ("TORCH_HOME", "torch")):
        os.environ.setdefault(key, str(cache / subdir))
    selected_mode = args.mode
    with run_record(config, args):
        # Load heavy modules only for the requested mode, after logging begins.
        if selected_mode == "correction_prepare_lora":
            from src.correction.prepare_lora import run_preparation
            run_preparation(config, args)
        elif selected_mode == "correction_train":
            from src.correction.train import run_training
            run_training(config, args)
        elif selected_mode == "correction_reliability":
            from src.correction.reliability import run_reliability
            run_reliability(config, args)
        elif selected_mode == "update":
            from src.update import run_update
            run_update(config, args)
        elif selected_mode == "offline":
            from src.offline import offline
            offline(str(PROJECT_ROOT), args.dataset, args.model_name,
                    args.augment_model, args.type, config)
        else:
            from src.online import online
            online(str(PROJECT_ROOT), args.dataset, args.model_name,
                   args.augment_model, args.type, config, args.k, update_version=args.update_version)


if __name__ == "__main__":
    main()
