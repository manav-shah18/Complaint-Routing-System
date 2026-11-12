"""
Live training progress bar for your terminal.

    python -m server.nlp.training.monitor

Redraws in place every few seconds, showing overall progress through the
experiment batch, a bar for the epoch currently running, and the results of
everything already finished — with each run's scores compared against the
baseline it has to beat.

Where the numbers come from
---------------------------
Two independent sources, so it works no matter how training was started:

1. `{run}_progress.json` — written by nlp/training/train.py after every
   epoch. This is the reliable path for any run started from now on.
2. `--log <file>` — the stdout of a batch script. Parsed for
   `===== n/N name =====` headers and `epoch X/Y (...)` lines, so a run that
   began before progress files existed can still be followed.

Completed runs are read from `{run}_training_log.csv`, which train.py writes
when a run finishes.

Press Ctrl+C to stop watching; it does not affect the training itself.
"""

import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime

SAVED_MODELS_DIR = "server/nlp/saved_models"

# Baselines each experiment is trying to beat (validation).
BASELINES = {"department": 0.8102, "urgency": 0.8753, "label": "gru_multitask"}

# Every run the full programme is expected to produce, so overall progress can
# be shown without needing a batch script's stdout.
EXPECTED_RUNS = [
    "ffnn", "lstm", "gru", "gru_multitask", "lstm_multitask", "ffnn_sgd", "ffnn_rmsprop",
    "gru_multitask_sched", "gru_multitask_focal", "gru_multitask_mha", "gru_multitask_big",
    "gru_sgd", "gru_rmsprop", "gru_multitask_pretrained", "gru_multitask_rand300",
    # Third wave: the two changes that actually beat the baseline, combined.
    "gru_multitask_rmsprop", "gru_multitask_rmsprop_big",
]

HEADER_RE = re.compile(r"=====\s*(\d+)\s*/\s*(\d+)\s+(.+?)\s*=====")
EPOCH_RE = re.compile(
    r"epoch (\d+)/(\d+) \(([\d.]+)s\).*?val_dept_macroF1=([\d.]+)(?:.*?val_urgency_macroF1=([\d.]+))?"
)
BEST_RE = re.compile(r"Best val department macro-F1: ([\d.]+)")


def enable_ansi() -> None:
    """Windows consoles need VT processing turned on before ANSI codes work."""
    if os.name == "nt":
        os.system("")


def bar(done: int, total: int, width: int = 30) -> str:
    if total <= 0:
        return "-" * width
    filled = int(width * done / total)
    return "#" * filled + "." * (width - filled)


def training_is_running() -> bool:
    if os.name != "nt":
        try:
            out = subprocess.run(["pgrep", "-f", "server.nlp.training.train"],
                                 capture_output=True, text=True, timeout=15).stdout
            return bool(out.strip())
        except Exception:
            return False
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*server.nlp.training.train*' } | "
             "Measure-Object | Select-Object -ExpandProperty Count"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return out.isdigit() and int(out) > 0
    except Exception:
        return False


def completed_runs() -> list:
    """Finished runs, from their training-log CSVs."""
    runs = []
    for path in sorted(glob.glob(os.path.join(SAVED_MODELS_DIR, "*_training_log.csv"))):
        run = os.path.basename(path).replace("_training_log.csv", "")
        try:
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        except OSError:
            continue
        if not rows:
            continue
        dept = max(float(r["val_dept_macro_f1"]) for r in rows)
        urgency_values = [float(r["val_urgency_macro_f1"]) for r in rows if r.get("val_urgency_macro_f1")]
        runs.append({
            "run": run,
            "dept": dept,
            "urgency": max(urgency_values) if urgency_values else None,
            "epochs": len(rows),
            "mtime": os.path.getmtime(path),
        })
    return sorted(runs, key=lambda r: r["mtime"])


def live_from_progress_files() -> dict:
    """Most recently updated progress file, if it is still fresh."""
    newest, newest_time = None, 0.0
    for path in glob.glob(os.path.join(SAVED_MODELS_DIR, "*_progress.json")):
        try:
            mtime = os.path.getmtime(path)
            if mtime > newest_time:
                with open(path, encoding="utf-8") as f:
                    newest, newest_time = json.load(f), mtime
        except (OSError, json.JSONDecodeError):
            continue
    # Ignore leftovers from a run that ended long ago.
    if newest and time.time() - newest_time < 3600:
        return newest
    return {}


def parse_log(path: str) -> dict:
    """Current experiment and epoch, parsed from a batch script's stdout."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return {}

    state = {"index": None, "total": None, "name": None, "epoch": None,
             "total_epochs": None, "secs": None, "dept": None, "urgency": None,
             "finished": []}

    for line in lines:
        header = HEADER_RE.search(line)
        if header:
            if state["name"]:
                state["finished"].append(state["name"])
            state.update(index=int(header.group(1)), total=int(header.group(2)),
                         name=header.group(3), epoch=None, dept=None, urgency=None)
            continue

        epoch = EPOCH_RE.search(line)
        if epoch:
            state.update(epoch=int(epoch.group(1)), total_epochs=int(epoch.group(2)),
                         secs=float(epoch.group(3)), dept=float(epoch.group(4)),
                         urgency=float(epoch.group(5)) if epoch.group(5) else None)
            continue

        best = BEST_RE.search(line)
        if best:
            state["epoch"] = state["total_epochs"]
    return state


def delta(value, baseline) -> str:
    if value is None:
        return "     -"
    diff = value - baseline
    return f"{diff:+.4f}"


def render(log_path: str) -> bool:
    """Draw one frame. Returns True when everything looks finished."""
    running = training_is_running()
    log = parse_log(log_path) if log_path and os.path.exists(log_path) else {}
    live = live_from_progress_files()
    done = completed_runs()

    lines = []
    lines.append("=" * 76)
    lines.append(f" TRAINING PROGRESS   {datetime.now().strftime('%H:%M:%S')}"
                 f"        {'RUNNING' if running else 'IDLE'}")
    lines.append("=" * 76)
    lines.append("")

    # Overall progress across the whole programme of runs. Derived from which
    # training logs exist, so it works with or without a batch script's stdout.
    finished_names = {r["run"] for r in done}
    completed = sum(1 for r in EXPECTED_RUNS if r in finished_names)
    lines.append(f" Overall  [{bar(completed, len(EXPECTED_RUNS))}]  "
                 f"{completed}/{len(EXPECTED_RUNS)} runs complete")
    if log.get("index") and log.get("total"):
        lines.append(f"          current batch: experiment {log['index']} of {log['total']}")
    lines.append("")

    # Current epoch
    epoch = log.get("epoch") or live.get("epoch")
    total_epochs = log.get("total_epochs") or live.get("total_epochs")
    name = log.get("name") or live.get("run_name")

    if running and epoch and total_epochs:
        secs = log.get("secs") or live.get("elapsed_sec") or 0
        remaining = max(0, total_epochs - epoch)
        eta = remaining * secs / 60 if secs else 0
        lines.append(f" Now      {name}")
        lines.append(f"          [{bar(epoch, total_epochs)}]  epoch {epoch}/{total_epochs}"
                     f"   {secs/60:.1f} min/epoch   ETA ~{eta:.0f} min")
        dept = log.get("dept") if log.get("dept") is not None else live.get("val_dept_macro_f1")
        urgency = log.get("urgency") if log.get("urgency") is not None else live.get("val_urgency_macro_f1")
        if dept is not None:
            lines.append(f"          latest: dept {dept:.4f} ({delta(dept, BASELINES['department'])})"
                         + (f"   urgency {urgency:.4f} ({delta(urgency, BASELINES['urgency'])})"
                            if urgency is not None else ""))
        lines.append("")
    elif running:
        # Training is alive but has not reported an epoch yet: either it is
        # still loading data, or it was started before per-epoch progress
        # files existed (pass --log <batch stdout> to follow those).
        lines.append(" Now      training is running, waiting for the first epoch to report...")
        lines.append("          (started before progress files existed? add --log <batch log>)")
        lines.append("")
    else:
        lines.append(" Now      nothing training right now")
        lines.append("")

    # Finished runs
    lines.append(f" Finished runs ({len(done)})   vs baseline {BASELINES['label']}"
                 f" dept {BASELINES['department']:.4f} / urgency {BASELINES['urgency']:.4f}")
    lines.append(f" {'run':26s} {'dept':>8s} {'vs base':>9s} {'urgency':>9s} {'vs base':>9s}")
    for r in done[-14:]:
        urgency = f"{r['urgency']:.4f}" if r["urgency"] else "       -"
        lines.append(f" {r['run']:26s} {r['dept']:>8.4f} {delta(r['dept'], BASELINES['department']):>9s}"
                     f" {urgency:>9s} {delta(r['urgency'], BASELINES['urgency']):>9s}")

    lines.append("")
    lines.append(" Ctrl+C stops watching (training keeps going).")

    sys.stdout.write("\033[2J\033[H")          # clear screen, cursor home
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()

    return not running


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=None,
                        help="Batch-script stdout to follow (for runs started before progress files existed).")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between refreshes.")
    parser.add_argument("--once", action="store_true", help="Print a single frame and exit.")
    args = parser.parse_args()

    enable_ansi()

    if args.once:
        render(args.log)
        return

    idle_frames = 0
    try:
        while True:
            finished = render(args.log)
            idle_frames = idle_frames + 1 if finished else 0
            # Only stop once it has been idle a while, so a gap between two
            # runs in a batch is not mistaken for the end.
            if idle_frames >= 12:
                print("\nNo training running. Exiting.")
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped watching. Training is unaffected.")


if __name__ == "__main__":
    main()
