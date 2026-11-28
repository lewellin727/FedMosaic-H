"""Prepare calibration and generate 2/3/4/8-bit GPTQ checkpoints."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone

from .common import (ROOT, SUPPORTED_BITS, checkpoint_manifest, load_config,
                     read_json, resolve, sha256, write_json)

from src.runtime import Tee, log_event


@contextmanager
def logging_run(config, args):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "logs/quant" / stamp
    folder.mkdir(parents=True, exist_ok=False)
    state_path = ROOT / "results/quant" / stamp / "run.json"
    record = {"status": "running", "argv": sys.argv,
              "python": sys.executable, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
              "started_at": datetime.now(timezone.utc).isoformat(), "outputs": []}
    write_json(state_path, record)
    old_out, old_err = sys.stdout, sys.stderr
    with (folder/"console.log").open("w",encoding="utf-8",buffering=1) as log:
        sys.stdout, sys.stderr = Tee(old_out,log), Tee(old_err,log)
        try:
            log_event("[START] Quantization", log=folder / "console.log", state=state_path)
            log_event("[COMMAND]", command=" ".join(sys.argv))
            yield record
        except BaseException as exc:
            record["status"]="failed";record["error"]=f"{type(exc).__name__}: {exc}"
            log_event("[FAILED] Quantization", error=record["error"])
            traceback.print_exc(file=log)
            raise
        else: record["status"]="pending_validation" if record.get("validation_pending") else "completed"
        finally:
            record["finished_at"]=datetime.now(timezone.utc).isoformat()
            write_json(state_path, record)
            log_event("[END] Quantization", status=record["status"])
            sys.stdout.flush(); sys.stderr.flush()
            sys.stdout,sys.stderr=old_out,old_err


def generate(config, bits, device, defer_validation=False):
    from .calibration import load
    from .backend import require_backend, quantize, smoke_test
    require_backend(config)  # Fail before creating an output directory if dependency is missing.
    if not defer_validation:
        from .backend import require_training_dependencies
        require_training_dependencies()
    rows, calibration = load(config)
    final = Path(config["model_paths"][bits])
    staging = final.with_name(final.name+".building")
    if final.exists() or staging.exists():
        raise FileExistsError(f"Output or staging exists: {final}; no overwrite performed")
    staging.mkdir(parents=True)
    manifest = {"status":"running","bits":bits,"algorithm":"gptq","config":config,
                "calibration_sha256":calibration["files"]["calibration.json"],
                "base_model_path":config["base_model_path"],
                "base_config_sha256":sha256(Path(config["base_model_path"])/"config.json"),
                "base_weight_sha256":{p.name:sha256(p) for p in Path(config["base_model_path"]).glob("*.safetensors")},
                "gptqmodel_version":importlib.metadata.version("gptqmodel")}
    write_json(staging/"quantization_manifest.json",manifest)
    try:
        quantize(config,bits,rows,staging,device)
        qconfig = read_json(staging/"config.json").get("quantization_config")
        if qconfig is None:
            qconfig = read_json(staging/"quantize_config.json")
        if qconfig["bits"] != bits or qconfig["group_size"] != config["group_size"]:
            raise ValueError("Saved quantization configuration differs")
        validation = read_json(resolve(config["calibration"]["output_dir"])/"validation.json")
        if not defer_validation:
            manifest["validation"] = smoke_test(config,bits,staging,validation,device)
        manifest["checkpoint_sha256"] = {
            str(p.relative_to(staging)): sha256(p) for p in staging.rglob("*")
            if p.is_file() and p.name != "quantization_manifest.json"}
        if not any(name.endswith(".safetensors") for name in manifest["checkpoint_sha256"]):
            raise ValueError("No saved safetensors weights found")
        manifest["status"]="quantized_pending_validation" if defer_validation else "completed"
        write_json(staging/"quantization_manifest.json",manifest)
        if defer_validation:
            print(f"Saved {bits}-bit weights; LoRA validation pending: {staging}", flush=True)
            return staging
        staging.rename(final)
        print(f"Completed {bits}-bit checkpoint: {final}",flush=True)
        return final
    except BaseException as exc:
        manifest["status"]="failed";manifest["error"]=f"{type(exc).__name__}: {exc}"
        write_json(staging/"quantization_manifest.json",manifest)
        raise



def finalize(config, bits, device):
    from .backend import smoke_test
    from .calibration import load
    load(config)
    final = Path(config["model_paths"][bits])
    staging = final.with_name(final.name + ".building")
    if final.exists():
        raise FileExistsError(final)
    meta = read_json(staging / "quantization_manifest.json")
    if meta["status"] != "quantized_pending_validation" or meta["bits"] != bits:
        raise ValueError("Staging checkpoint is not ready for validation")
    if meta["config"] != json.loads(json.dumps(config)):
        raise ValueError("Staging quantization config differs from current config")
    for name, expected in meta["checkpoint_sha256"].items():
        if sha256(staging/name) != expected:
            raise ValueError(f"Changed staging checkpoint: {name}")
    rows = read_json(resolve(config["calibration"]["output_dir"])/"validation.json")
    meta["validation"] = smoke_test(config, bits, staging, rows, device)
    meta["status"] = "completed"
    write_json(staging/"quantization_manifest.json", meta)
    staging.rename(final)
    print(f"Validated and completed {bits}-bit checkpoint: {final}", flush=True)
    return final


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=str(ROOT/"config.yaml"))
    parser.add_argument("--action",choices=["prepare","check","quantize","validate","finalize"],default="check")
    parser.add_argument("--bits",type=int,nargs="+",choices=list(SUPPORTED_BITS))
    parser.add_argument("--device",help="Explicit device, e.g. cuda:0 after setting CUDA_VISIBLE_DEVICES")
    parser.add_argument("--defer-validation", action="store_true", help="Save weights as pending; finalize after dependencies are ready")
    args=parser.parse_args();config,_=load_config(args.config)
    bits=args.bits or config["bits"]
    if len(set(bits))!=len(bits):parser.error("Duplicate bitwidths")
    if args.action in ("quantize","validate","finalize") and not args.device:
        parser.error("GPU operations require an explicit --device")
    with logging_run(config,args) as record:
        if args.action=="prepare":
            from .calibration import prepare
            prepare(config)
            record["outputs"].append(str(resolve(config["calibration"]["output_dir"])))
        elif args.action=="check":
            try: print("GPTQModel:",importlib.metadata.version("gptqmodel"))
            except importlib.metadata.PackageNotFoundError: print("GPTQModel: not installed")
            print("Calibration ready:",(resolve(config["calibration"]["output_dir"])/"manifest.json").is_file())
            for bit in bits:print(json.dumps(checkpoint_manifest(config,bit)))
        elif args.action=="quantize":
            for bit in bits:record["outputs"].append(str(generate(config,bit,args.device,args.defer_validation)))
            if args.defer_validation:record["validation_pending"]=True
        elif args.action=="finalize":
            for bit in bits:record["outputs"].append(str(finalize(config,bit,args.device)))
        else:
            from .backend import smoke_test
            from .calibration import load
            load(config)
            rows=read_json(resolve(config["calibration"]["output_dir"])/"validation.json")
            for bit in bits:
                status=checkpoint_manifest(config,bit)
                if not status["ready"]:raise ValueError(status)
                path=Path(status["path"]);meta=read_json(path/"quantization_manifest.json")
                for name,expected in meta["checkpoint_sha256"].items():
                    if sha256(path/name)!=expected:raise ValueError(f"Changed checkpoint file {name}")
                print(json.dumps(smoke_test(config,bit,path,rows,args.device),indent=2))


if __name__=="__main__":
    main()
