"""
Shifts the urgency head toward High, using the human labels to measure the cost.

The problem
-----------
The urgency head was trained on the keyword heuristic in
server/nlp/labels/taxonomy.py, and inherited its main mistake: it under-calls
High. Scored against the human labels in datasets/urgency_labels.csv and
weighted to real traffic, it catches only ~35% of the complaints a person
calls High.

Why not just retrain on the human labels
----------------------------------------
There are 226 of them. Re-fitting even the single linear urgency layer on
them scored worse than leaving it alone (docs/evaluation.md, 2026-10-20).
226 labels are enough to MEASURE a trade-off, not to learn a new model.

The fix
-------
Add a fixed offset to the High logit before softmax. One number, chosen as a
product decision (how many false alarms is a caught urgent complaint worth?)
from the trade-off table this script prints - not fitted to maximise a score.
Department routing is untouched: only urgency logits move.

The sample is not representative
--------------------------------
urgency_labelling.py drew EQUAL thirds per heuristic class, but real traffic
is ~74% heuristic-Low. Every rate below is importance-weighted back to the
real class mix (weight = real share / sample share of the row's heuristic
class), so "flags 15% as High" means 15% of real complaints, not of the sample.

Usage:
    python -m server.nlp.evaluation.urgency_adjustment                  # writes the default offset
    python -m server.nlp.evaluation.urgency_adjustment --high-offset 1.5
    python -m server.nlp.evaluation.urgency_adjustment --dry-run        # table only, writes nothing
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from server.nlp.evaluation.evaluate import get_device, load_checkpoint
from server.nlp.evaluation.urgency_labelling import DEFAULT_OUTPUT as LABEL_FILE
from server.nlp.evaluation.urgency_labelling import TEST_CSV, load_human_labels
from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy

SAVED_MODELS_DIR = "server/nlp/saved_models"
ADJUSTMENT_PATH = os.path.join(SAVED_MODELS_DIR, "urgency_adjustment.json")

# Chosen 2026-10-20 (see docs/evaluation.md): flags about as many complaints
# High as the human labels say really are High (~15% of traffic).
DEFAULT_HIGH_OFFSET = 2.5
TABLE_OFFSETS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
HIGH = taxonomy.urgency_to_index["High"]
LOW = taxonomy.urgency_to_index["Low"]


def urgency_logits(run_name: str, texts) -> np.ndarray:
    """Raw (unadjusted) urgency logits for already-preprocessed texts."""
    device = get_device()
    model, model_type, multi_task = load_checkpoint(run_name, device)
    if model_type == "ffnn" or not multi_task:
        raise SystemExit(f"{run_name} has no sequence urgency head to adjust.")
    fe = FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json"))

    out = []
    with torch.no_grad():
        for start in range(0, len(texts), 256):
            sequences, lengths = [], []
            for text in texts[start:start + 256]:
                tokens = str(text).split()
                lengths.append(min(len(tokens), fe.max_sequence_length) or 1)
                sequences.append(fe.prepare_features(tokens)["sequence"])
            output = model(torch.tensor(sequences, device=device), torch.tensor(lengths, device=device))
            out.append(output.urgency_logits.cpu().numpy())
    return np.concatenate(out)


def population_weights(heuristic: np.ndarray, real_heuristic: pd.Series) -> np.ndarray:
    """Importance weight per row: real share / sample share of its heuristic class."""
    real = real_heuristic.value_counts(normalize=True)
    real = np.array([real.get(level, 0.0) for level in taxonomy.URGENCY_LEVELS])
    sample = np.bincount(heuristic, minlength=len(taxonomy.URGENCY_LEVELS)) / len(heuristic)
    ratio = np.divide(real, sample, out=np.zeros_like(real), where=sample > 0)
    return ratio[heuristic]


def tradeoff(logits, human, weights, high_offset: float) -> dict:
    offsets = np.zeros(len(taxonomy.URGENCY_LEVELS))
    offsets[HIGH] = high_offset
    pred = (logits + offsets).argmax(1)
    truly_low = np.average(human == LOW, weights=weights)
    return {
        "high_offset": high_offset,
        "flagged_high": float(np.average(pred == HIGH, weights=weights)),
        "high_recall": float(recall_score(human, pred, labels=[HIGH], average="macro", sample_weight=weights, zero_division=0)),
        "high_precision": float(precision_score(human, pred, labels=[HIGH], average="macro", sample_weight=weights, zero_division=0)),
        "accuracy": float(accuracy_score(human, pred, sample_weight=weights)),
        "macro_f1": float(f1_score(human, pred, average="macro", sample_weight=weights, zero_division=0)),
        "low_flagged_high": float(np.average((pred == HIGH) & (human == LOW), weights=weights) / truly_low) if truly_low else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Run to adjust (default: production urgency model).")
    parser.add_argument("--high-offset", type=float, default=DEFAULT_HIGH_OFFSET)
    parser.add_argument("--file", default=LABEL_FILE, help="Human label file.")
    parser.add_argument("--dry-run", action="store_true", help="Print the trade-off table, write nothing.")
    args = parser.parse_args()

    run_name = args.run
    if run_name is None:
        with open(os.path.join(SAVED_MODELS_DIR, "production_model.json"), encoding="utf-8") as f:
            config = json.load(f)
        run_name = config["urgency"]["run_name"] if config.get("composite") else config["run_name"]

    labels = load_human_labels(args.file)
    labels = labels[labels["human_urgency"].notna()]
    test = pd.read_csv(TEST_CSV)
    merged = labels[["Complaint ID", "human_urgency"]].merge(test, on="Complaint ID", how="inner")
    if len(merged) != len(labels):
        raise SystemExit(f"{len(labels) - len(merged)} labelled IDs are not in {TEST_CSV}.")

    human = merged["human_urgency"].map(taxonomy.urgency_to_index).to_numpy()
    heuristic = merged["urgency"].map(taxonomy.urgency_to_index).to_numpy()
    weights = population_weights(heuristic, test["urgency"])
    logits = urgency_logits(run_name, merged["processed_text"].fillna("").tolist())

    print(f"{run_name}: {len(merged)} human-labelled complaints, rates weighted to real traffic")
    print(f"Estimated share of real traffic a human calls High: {np.average(human == HIGH, weights=weights):.3f}\n")
    print(f"{'offset':>6} {'flag High':>9} {'High recall':>11} {'High prec':>9} {'acc':>6} {'macroF1':>7} {'Low->High':>9}")
    for offset in sorted(set(TABLE_OFFSETS + [args.high_offset])):
        r = tradeoff(logits, human, weights, offset)
        mark = "  <- chosen" if offset == args.high_offset else ""
        print(f"{offset:>6} {r['flagged_high']:>9.3f} {r['high_recall']:>11.3f} {r['high_precision']:>9.3f} "
              f"{r['accuracy']:>6.3f} {r['macro_f1']:>7.3f} {r['low_flagged_high']:>9.3f}{mark}")

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return

    offsets = {level: 0.0 for level in taxonomy.URGENCY_LEVELS}
    offsets["High"] = args.high_offset
    with open(ADJUSTMENT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "run_name": run_name,
            "offsets": offsets,
            "label_file": args.file,
            "labelled_rows": int(len(merged)),
            "before": tradeoff(logits, human, weights, 0.0),
            "after": tradeoff(logits, human, weights, args.high_offset),
            "note": "Rates are importance-weighted to real traffic and measured on the same rows the offset "
                    "was chosen from (one hand-picked number, so optimism is small but non-zero). "
                    "See docs/evaluation.md 2026-10-20.",
        }, f, indent=2)
    print(f"\nWritten to {ADJUSTMENT_PATH}. Restart the server to pick it up.")


if __name__ == "__main__":
    main()
