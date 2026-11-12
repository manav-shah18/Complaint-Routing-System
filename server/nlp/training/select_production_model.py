"""
Picks the production model(s) and records the choice.

Chooses the best model PER HEAD rather than one winner overall, because the
two heads do not peak on the same architecture. Measured on validation:

    run              dept macro-F1    urgency macro-F1
    lstm_multitask         0.8126               0.8408
    gru_multitask          0.8102               0.8753   <- much better urgency
    gru                    0.8111                  n/a
    lstm                   0.8092                  n/a
    ffnn                   0.6658                  n/a

Taking department from lstm_multitask and urgency from gru_multitask beats
either model used alone. Both are sequence models over the same vocabulary,
so they consume the identical input tensor and the composite costs one extra
forward pass.

Selection always uses VALIDATION scores — the test split is touched once, at
final reporting, so it never influences model choice.

Usage:
    python -m server.nlp.training.select_production_model
    python -m server.nlp.training.select_production_model --single   # one model for both heads
"""

import argparse
import csv
import glob
import json
import os

import torch

SAVED_MODELS_DIR = "server/nlp/saved_models"
PRODUCTION_CONFIG = os.path.join(SAVED_MODELS_DIR, "production_model.json")


# Runs that must never be servable, matched on run name.
#   *_hpsearch  - hyperparameter-search trials, trained at a reduced epoch
#                 budget, so their scores are not comparable to full runs and a
#                 trial could otherwise win selection by accident.
#   *_smoketest - throwaway pipeline checks.
EXCLUDED_SUFFIXES = ("_hpsearch", "_smoketest")


def urgency_at_saved_checkpoint(rows: list) -> "float | None":
    """
    The urgency score belonging to the epoch actually saved to disk - not the
    best urgency seen across all epochs.

    train.py saves a NEW checkpoint every time val department macro-F1
    strictly improves (`if val_metrics["dept_macro_f1"] > best_val_f1`), so
    the run's `_best.pt` holds whichever epoch's weights were on disk when
    department last improved. Urgency is a second, independent head sharing
    those same weights - its score at THAT epoch, not its best score at any
    epoch, is what the saved checkpoint can actually do.

    Bug this replaces: taking max(urgency) over every epoch overstated
    urgency whenever the two heads peaked at different points in training,
    which they routinely do. Concretely, for the model this project served:
    the training log's overall best urgency was 0.8934, but that came from a
    LATER epoch than the one department peaked at and the checkpoint was
    saved from; the epoch actually on disk scores 0.8827. That 0.0107 gap
    directly affects the tie-break in main() below, which compares urgency
    against another run's score to within a small tolerance.
    """
    checkpoint_epoch, best_dept = None, -1.0
    for row in rows:
        dept = float(row["val_dept_macro_f1"])
        if dept > best_dept:
            best_dept = dept
            checkpoint_epoch = row

    if checkpoint_epoch is None or not checkpoint_epoch.get("val_urgency_macro_f1"):
        return None
    return float(checkpoint_epoch["val_urgency_macro_f1"])


def collect_candidates() -> list:
    candidates = []
    for path in sorted(glob.glob(os.path.join(SAVED_MODELS_DIR, "*_best.pt"))):
        run_name = os.path.basename(path).replace("_best.pt", "")
        if run_name.endswith(EXCLUDED_SUFFIXES):
            print(f"Skipping {run_name} (not a comparable full-length run).")
            continue
        # A run's training log is written only when the run finishes, so its
        # absence means the run was interrupted. Such a checkpoint is real - it
        # holds the best epoch so far - but it is not a comparable result, and
        # serving a half-trained model by accident is exactly the kind of thing
        # that should be impossible rather than merely unlikely. This case is
        # not hypothetical: a cancelled experiment left one behind.
        log_path = os.path.join(SAVED_MODELS_DIR, f"{run_name}_training_log.csv")
        if not os.path.exists(log_path):
            print(f"Skipping {run_name} (no training log - the run did not finish).")
            continue

        checkpoint = torch.load(path, map_location="cpu")

        with open(log_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        urgency_f1 = urgency_at_saved_checkpoint(rows)

        candidates.append({
            "run_name": run_name,
            "model_type": checkpoint["model_type"],
            "multi_task": checkpoint["multi_task"],
            "val_dept_macro_f1": checkpoint["val_dept_macro_f1"],
            "val_urgency_macro_f1": urgency_f1,
            "optimizer": checkpoint["model_cfg"].get("optimizer"),
        })
    return candidates


def find_tied_single_model(candidates: list, best_dept: dict, best_urgency: dict, tolerance: float):
    """
    A single multi-task model that is statistically tied with both per-head
    winners, or None.

    Why a tie-break is needed
    -------------------------
    Optimising each head independently maximises two numbers and ignores
    everything else about serving. It picked a composite whose department model
    led by 0.0002 macro-F1 - a rounding artifact, far inside the +/-0.007
    bootstrap interval measured in docs/evaluation.md - while costing a second
    checkpoint, a second forward pass, two attention maps that disagree in the
    UI explanation panel, and (measured) a higher false-review rate on short
    typed complaints.

    So when one model comes within `tolerance` of both winners, prefer it. The
    tolerance is not arbitrary: paired bootstrap intervals on this test set are
    roughly 0.007-0.013 wide, so a gap below 0.005 is noise, and choosing on
    serving grounds instead is honest rather than opportunistic. Among tied
    candidates the highest combined score wins, so the rule is deterministic.
    """
    tied = [
        c for c in candidates
        if c["val_urgency_macro_f1"] is not None
        and c["val_dept_macro_f1"] >= best_dept["val_dept_macro_f1"] - tolerance
        and c["val_urgency_macro_f1"] >= best_urgency["val_urgency_macro_f1"] - tolerance
    ]
    if not tied:
        return None
    return max(tied, key=lambda c: c["val_dept_macro_f1"] + c["val_urgency_macro_f1"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", action="store_true",
                        help="Use one model for both heads instead of the best per head.")
    parser.add_argument("--tie-break-tolerance", type=float, default=0.005,
                        help="Prefer one model when it is within this macro-F1 of both per-head bests.")
    parser.add_argument("--no-tie-break", action="store_true",
                        help="Always take the best model per head, even when a single model ties.")
    args = parser.parse_args()

    candidates = collect_candidates()
    if not candidates:
        raise SystemExit(f"No checkpoints found in {SAVED_MODELS_DIR}/. Train a model first.")

    print(f"{'run':24s} {'type':6s} {'multi':6s} {'optim':9s} {'dept F1':>9s} {'urgency F1':>11s}")
    for c in sorted(candidates, key=lambda x: x["val_dept_macro_f1"], reverse=True):
        urgency = f"{c['val_urgency_macro_f1']:.4f}" if c["val_urgency_macro_f1"] else "-"
        print(f"{c['run_name']:24s} {c['model_type']:6s} {str(c['multi_task']):6s} "
              f"{str(c['optimizer']):9s} {c['val_dept_macro_f1']:>9.4f} {urgency:>11s}")

    best_dept = max(candidates, key=lambda c: c["val_dept_macro_f1"])

    urgency_capable = [c for c in candidates if c["val_urgency_macro_f1"] is not None]
    best_urgency = max(urgency_capable, key=lambda c: c["val_urgency_macro_f1"]) if urgency_capable else None

    # Prefer one model over a two-model composite when the difference is noise.
    tied_single = None
    if not args.single and not args.no_tie_break and best_urgency is not None \
            and best_urgency["run_name"] != best_dept["run_name"]:
        tied_single = find_tied_single_model(candidates, best_dept, best_urgency,
                                             args.tie_break_tolerance)
        if tied_single is not None:
            print(f"\nTie-break: {tied_single['run_name']} is within "
                  f"{args.tie_break_tolerance:.3f} macro-F1 of both per-head winners")
            print(f"  department  {tied_single['val_dept_macro_f1']:.4f} vs "
                  f"{best_dept['val_dept_macro_f1']:.4f} ({best_dept['run_name']})")
            print(f"  urgency     {tied_single['val_urgency_macro_f1']:.4f} vs "
                  f"{best_urgency['val_urgency_macro_f1']:.4f} ({best_urgency['run_name']})")
            print("  -> serving one model instead of two (one checkpoint, one forward pass,")
            print("     one attention map for the UI explanation).")
            best_dept = tied_single

    if args.single or tied_single is not None or best_urgency is None \
            or best_urgency["run_name"] == best_dept["run_name"]:
        config = {
            "composite": False,
            "run_name": best_dept["run_name"],
            "model_type": best_dept["model_type"],
            "multi_task": best_dept["multi_task"],
            "val_dept_macro_f1": best_dept["val_dept_macro_f1"],
            "val_urgency_macro_f1": best_dept["val_urgency_macro_f1"],
            "optimizer": best_dept["optimizer"],
        }
        print(f"\nSelected: {best_dept['run_name']} for both heads.")
        if not best_dept["multi_task"]:
            print("NOTE: no urgency head - live urgency will use the heuristic fallback.")
    else:
        config = {
            "composite": True,
            "department": {
                "run_name": best_dept["run_name"],
                "val_dept_macro_f1": best_dept["val_dept_macro_f1"],
            },
            "urgency": {
                "run_name": best_urgency["run_name"],
                "val_urgency_macro_f1": best_urgency["val_urgency_macro_f1"],
            },
            # Kept so older readers of this file still find a usable model name.
            "run_name": best_dept["run_name"],
        }
        print(f"\nComposite selected (best model per head):")
        print(f"  department -> {best_dept['run_name']} (val macro-F1 {best_dept['val_dept_macro_f1']:.4f})")
        print(f"  urgency    -> {best_urgency['run_name']} (val macro-F1 {best_urgency['val_urgency_macro_f1']:.4f})")
        gain = best_urgency["val_urgency_macro_f1"] - (best_dept["val_urgency_macro_f1"] or 0)
        if best_dept["val_urgency_macro_f1"]:
            print(f"  urgency gain over using {best_dept['run_name']} alone: +{gain:.4f}")

    with open(PRODUCTION_CONFIG, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Written to {PRODUCTION_CONFIG}")


if __name__ == "__main__":
    main()
