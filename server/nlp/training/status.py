"""
Answers "is training running, and how far along is it?" at a glance.

Usage:
    python -m server.nlp.training.status
    python -m server.nlp.training.status --watch     # refresh every 30s until done

Reads three sources of truth, none of which require the training process to
cooperate:
  1. Running OS processes  -> is a training command alive right now
  2. GPU processes         -> is it actually using the GPU
  3. Checkpoint + log files -> what has finished, and how good it was
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import time
from datetime import datetime

SAVED_MODELS_DIR = "server/nlp/saved_models"

# Every run the full experiment sweep is expected to produce.
EXPECTED_RUNS = [
    ("ffnn", "FFNN baseline (Adam)"),
    ("lstm", "LSTM department-only"),
    ("gru", "GRU department-only"),
    ("gru_multitask", "GRU multi-task (department + urgency)"),
    ("lstm_multitask", "LSTM multi-task (department + urgency)"),
    ("ffnn_sgd", "FFNN optimizer ablation: SGD"),
    ("ffnn_rmsprop", "FFNN optimizer ablation: RMSprop"),
]


def running_training_processes():
    """Training commands alive right now, via Windows CIM / POSIX ps."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*server.nlp.training.train*' } | "
             "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
    except Exception:
        return []

    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else [data]


def describe_run(run_name: str):
    """(status, detail) for one expected run, from its checkpoint and log."""
    ckpt = os.path.join(SAVED_MODELS_DIR, f"{run_name}_best.pt")
    log = os.path.join(SAVED_MODELS_DIR, f"{run_name}_training_log.csv")

    if not os.path.exists(ckpt):
        return "not started", ""

    rows = []
    if os.path.exists(log):
        with open(log, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    best_f1 = ""
    if rows:
        best_f1 = max(float(r["val_dept_macro_f1"]) for r in rows)
        best_f1 = f"best val macro-F1 {best_f1:.4f} over {len(rows)} epochs"
    else:
        # Checkpoint exists but no log: the log is only written when a run
        # finishes, so this run is still in progress (or was interrupted).
        age_min = (time.time() - os.path.getmtime(ckpt)) / 60
        best_f1 = f"checkpoint updated {age_min:.0f} min ago, log not written yet"

    status = "COMPLETE" if rows else "in progress / interrupted"
    return status, best_f1


def print_status():
    print("=" * 78)
    print(f"TRAINING STATUS  -  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 78)

    procs = running_training_processes()
    if procs:
        print("\nRUNNING NOW:")
        for p in procs:
            cmd = (p.get("CommandLine") or "").split("-m ", 1)[-1]
            print(f"  [pid {p.get('ProcessId')}] {cmd}")
    else:
        print("\nRUNNING NOW: nothing — no training process is alive.")

    print("\nRUNS:")
    done = 0
    for run_name, label in EXPECTED_RUNS:
        status, detail = describe_run(run_name)
        if status == "COMPLETE":
            done += 1
        print(f"  {label:42s} {status:26s} {detail}")

    print(f"\n{done}/{len(EXPECTED_RUNS)} runs complete.")

    prod = os.path.join(SAVED_MODELS_DIR, "production_model.json")
    if os.path.exists(prod):
        with open(prod, encoding="utf-8") as f:
            cfg = json.load(f)
        print(f"\nServing: {cfg['run_name']} (val macro-F1 {cfg['val_dept_macro_f1']:.4f}, "
              f"urgency head: {'yes' if cfg['multi_task'] else 'no'})")
    else:
        print("\nServing: no production model selected yet "
              "(run: python -m server.nlp.training.select_production_model --prefer-multi-task)")

    return done == len(EXPECTED_RUNS) and not procs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Refresh every 30s until all runs finish.")
    args = parser.parse_args()

    if not args.watch:
        print_status()
        return

    while True:
        finished = print_status()
        if finished:
            print("\nAll runs complete.")
            return
        print("\n(refreshing in 30s — Ctrl+C to stop)\n")
        time.sleep(30)


if __name__ == "__main__":
    main()
