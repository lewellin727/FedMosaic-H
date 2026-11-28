"""Readable live logs and configuration access without model imports."""
import logging
import os
from pathlib import Path
import re
import shlex
import sys
import time
import traceback
from contextlib import contextmanager
from threading import Lock, local
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_RUN_STARTED = time.monotonic()
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))")
_PROGRESS_BAR = re.compile(r"\b\d{1,3}%\|")


def load_config(path=None):
    path = Path(path or PROJECT_ROOT / "config.yaml").expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for key, value in config["paths"].items():
        p = Path(value).expanduser()
        config["paths"][key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    return config


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def clean_log_line(text):
    """Keep warnings and print output, strip terminal colors and progress bars."""
    text = _ANSI.sub("", text).replace("\r", "")
    return "" if _PROGRESS_BAR.search(text) else text


def format_duration(seconds):
    seconds = int(max(0, seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def log_event(message, **fields):
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    details = " | ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    print(f"[{timestamp}] {message}" + (f" | {details}" if details else ""), flush=True)


def log_progress(stage, completed, total, started_at=None):
    started_at = _RUN_STARTED if started_at is None else started_at
    percent = 100 * completed / total if total else 0
    log_event(f"[PROGRESS] {stage}", completed=f"{completed}/{total}",
              progress=f"{percent:.1f}%",
              elapsed=format_duration(time.monotonic() - started_at))


def log_metrics(metrics):
    log_event("[METRICS]", **{name: f"{float(value):.6f}" for name, value in metrics.items()})


class Tee:
    """Write each complete plain-text line to the console and a single log."""
    def __init__(self, console, log):
        self.console, self.log = console, log
        self.state = local()
        self.lock = Lock()

    def _emit(self, line):
        line = clean_log_line(line)
        if line:
            with self.lock:
                self.console.write(line)
                self.log.write(line)
                self.log.flush()

    def write(self, text):
        pending = getattr(self.state, "pending", "")
        for part in re.split(r"(\r|\n)", _ANSI.sub("", text)):
            if part == "\r":
                pending = ""
            elif part == "\n":
                self._emit(pending + "\n")
                pending = ""
            else:
                pending += part
        self.state.pending = pending
        return len(text)

    def flush(self):
        pending = getattr(self.state, "pending", "")
        if pending:
            self._emit(pending + "\n")
            self.state.pending = ""
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.console, name)


def baseline_log_dir(config, baseline, run_id):
    return Path(config["paths"]["logs_dir"]) / "baseline-main-result" / baseline / run_id


def baseline_name(args):
    explicit = getattr(args, "baseline_name", None)
    if explicit:
        return explicit
    name = args.mode.removeprefix("baseline_")
    return {"stanRAG": "standard_rag", "cotRAG": "cot_rag",
            "augpe_embeddings": "augpe"}.get(name, name)


@contextmanager
def run_record(config, args):
    global _RUN_STARTED
    _RUN_STARTED = time.monotonic()
    run_id = args.run_id or new_run_id()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run-id must contain only letters, digits, _, . and -")
    config["run_id"] = run_id

    # A parallel launcher captures the complete task output into this one file.
    captured_log = os.environ.get("FEDMOSAIC_LOG_FILE")
    if captured_log:
        log_path = Path(captured_log)
        folder = log_path.parent
        log = None
    else:
        if args.mode.startswith("baseline_"):
            folder = baseline_log_dir(config, baseline_name(args), run_id) / args.dataset / args.type
        else:
            folder = Path(config["paths"]["logs_dir"]) / args.dataset / args.type / args.mode / run_id
        folder.mkdir(parents=True, exist_ok=False)
        log_path = folder / "console.log"
        log = log_path.open("w", encoding="utf-8", buffering=1)

    for key in ("lora_output_dir", "mask_output_dir"):
        config["train"][key] = str(Path(config["train"][key]) / run_id)
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["NO_COLOR"] = "1"
    logging.getLogger("transformers").setLevel(logging.WARNING)

    out, err = sys.stdout, sys.stderr
    if log is not None:
        sys.stdout, sys.stderr = Tee(out, log), Tee(err, log)
    try:
        log_event("[START]", run=run_id, mode=args.mode,
                  dataset=f"{args.dataset}/{args.type}",
                  GPU=os.environ.get("CUDA_VISIBLE_DEVICES", "default"))
        log_event("[SETTINGS]", model=getattr(args, "model_name", None),
                  phase=getattr(args, "phase", None), k=getattr(args, "k", None),
                  max_new_tokens=getattr(args, "max_new_tokens", None),
                  QA=f"[{getattr(args, 'query_start', 0)},{'all' if getattr(args, 'query_end', None) is None else args.query_end})")
        if not captured_log:
            log_event("[CONFIG]", path=getattr(args, "config", None))
        if args.mode.startswith("baseline_") or args.mode in ("offline", "online"):
            split = "test" if args.mode.startswith("baseline_") else config.get("data", {}).get("split", "test")
            log_event("[INPUT]", data=Path(config["paths"]["dataset_dir"]) / split / args.dataset / args.type,
                      model=config.get("models", {}).get(getattr(args, "model_name", "")))
        if not captured_log:
            log_event("[COMMAND]", command=shlex.join([sys.executable] + sys.argv))
            log_event("[LOG]", path=log_path)
        yield folder
    except BaseException as exc:
        log_event("[FAILED]", error=f"{type(exc).__name__}: {exc}",
                  elapsed=format_duration(time.monotonic() - _RUN_STARTED))
        # Captured tasks obtain the outer traceback once through stderr.
        if log is not None and not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            traceback.print_exc(file=log)
        raise
    else:
        log_event("[DONE]", elapsed=format_duration(time.monotonic() - _RUN_STARTED))
    finally:
        if log is not None:
            sys.stdout.flush()
            sys.stderr.flush()
        sys.stdout, sys.stderr = out, err
        if log is not None:
            log.close()
