"""
Temperature scaling: makes the confidence number mean what it says.

The problem
-----------
Softmax outputs are not probabilities in the everyday sense. Measured on the
test split before calibration, complaints the model scored ~0.85 were correct
only ~75% of the time - the model is systematically overconfident, which is
normal for a network trained to convergence with cross-entropy.

The fix
-------
Temperature scaling (Guo et al., 2017): divide the logits by a single scalar
T fitted on the VALIDATION split to minimise negative log-likelihood, then
reuse that T at inference. T > 1 softens overconfident predictions.

It cannot change any prediction - dividing every logit by the same positive
number leaves the argmax untouched - so accuracy and macro-F1 are exactly
unchanged. Only the confidence number moves, which is the point: the routing
layer's confidence threshold and anything shown to a user become meaningful.

Usage:
    python -m server.nlp.evaluation.calibrate                  # calibrate production department model
    python -m server.nlp.evaluation.calibrate --run gru_multitask
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from server.nlp.evaluation.evaluate import load_checkpoint
from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy
from server.nlp.prediction.quality import DEFAULT_MIN_CONFIDENCE
from server.nlp.training.datasets import ComplaintEmbeddingDataset, ComplaintSequenceDataset

SAVED_MODELS_DIR = "server/nlp/saved_models"
CALIBRATION_PATH = os.path.join(SAVED_MODELS_DIR, "calibration.json")

SPLITS = {
    "validation": ("datasets/validation/complaints_validation.csv",
                   "datasets/validation/embeddings_validation.npy"),
    "test": ("datasets/test/complaints_test.csv", "datasets/test/embeddings_test.npy"),
}


def collect_logits(run_name: str, split: str):
    """Runs the model over a split once and returns (logits, labels)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_type, _ = load_checkpoint(run_name, device)
    csv_path, npy_path = SPLITS[split]

    if model_type == "ffnn":
        ds = ComplaintEmbeddingDataset(csv_path, npy_path)
    else:
        fe = FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json"))
        ds = ComplaintSequenceDataset(csv_path, fe)

    from torch.utils.data import DataLoader

    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            if model_type == "ffnn":
                x, dept_labels, _ = batch
                out = model(x.to(device))
            else:
                seq, lengths, dept_labels, _ = batch
                out = model(seq.to(device), lengths.to(device))
            all_logits.append(out.department_logits.cpu())
            all_labels.append(dept_labels)

    return torch.cat(all_logits), torch.cat(all_labels)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Optimise a single scalar T to minimise NLL on the validation split."""
    log_t = torch.zeros(1, requires_grad=True)  # T = exp(log_t), keeps T > 0
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def reliability(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0):
    """Expected calibration error plus a per-bucket confidence/accuracy table."""
    probs = F.softmax(logits / temperature, dim=1)
    confidence, predicted = probs.max(dim=1)
    correct = (predicted == labels).float()

    rows, ece = [], 0.0
    edges = np.arange(0.0, 1.01, 0.1)
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence >= low) & (confidence < high if high < 1.0 else confidence <= 1.0)
        n = int(mask.sum())
        if n == 0:
            continue
        avg_conf = float(confidence[mask].mean())
        accuracy = float(correct[mask].mean())
        ece += (n / len(labels)) * abs(avg_conf - accuracy)
        rows.append({"bucket": f"{low:.1f}-{high:.1f}", "n": n,
                     "avg_confidence": round(avg_conf, 4), "accuracy": round(accuracy, 4)})
    return ece, rows


def derive_confidence_threshold(
    logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    target_accuracy: float = 0.50,
    max_flag_rate: float = 0.10,
):
    """
    Measure the confidence threshold the quality gate should use for THIS model.

    Why this is measured and not a constant
    ---------------------------------------
    The gate's cut-off used to be hard-coded at 0.50, a number measured once
    against lstm_multitask before temperature scaling existed. Every model
    produces a differently shaped softmax, and calibration moves it again, so a
    frozen constant silently changes meaning the moment the served model
    changes. It did: swapping the department model pushed the share of short
    complaints held for review from 9% to 15% at identical accuracy.

    The rule: hold back predictions the model cannot be trusted on, and no
    more. Of all candidate cut-offs, take the highest one where the held-back
    region is still no better than a coin flip (`target_accuracy`) and where we
    hold back no more than `max_flag_rate` of genuine complaints. Both
    constraints are needed - accuracy alone would creep upward and flag
    everything; a flag rate alone would not care whether the flagged
    predictions were actually bad.

    Fitted on the validation split, like the temperature, so the test split
    stays untouched.
    """
    probs = F.softmax(logits / temperature, dim=1)
    confidence, predicted = probs.max(dim=1)
    correct = (predicted == labels).float()

    chosen = None
    for candidate in np.arange(0.20, 0.91, 0.01):
        below = confidence < float(candidate)
        n_below = int(below.sum())
        if n_below == 0:
            continue
        flag_rate = n_below / len(labels)
        accuracy_below = float(correct[below].mean())
        if accuracy_below <= target_accuracy and flag_rate <= max_flag_rate:
            chosen = (float(candidate), flag_rate, accuracy_below)

    if chosen is None:
        # No cut-off satisfies both constraints (a very well separated model).
        # Fall back to the documented default rather than inventing one.
        return {
            "min_confidence": DEFAULT_MIN_CONFIDENCE,
            "flag_rate": None,
            "accuracy_below": None,
            "accuracy_above": None,
            "derived": False,
            "reason": "no candidate met both constraints; kept the default",
        }

    threshold, flag_rate, accuracy_below = chosen
    above = confidence >= threshold
    return {
        "min_confidence": round(threshold, 4),
        "flag_rate": round(flag_rate, 4),
        "accuracy_below": round(accuracy_below, 4),
        "accuracy_above": round(float(correct[above].mean()), 4),
        "derived": True,
        "target_accuracy": target_accuracy,
        "max_flag_rate": max_flag_rate,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Run name to calibrate (default: production department model).")
    parser.add_argument("--target-accuracy", type=float, default=0.50,
                        help="Held-back predictions must be no more accurate than this.")
    parser.add_argument("--max-flag-rate", type=float, default=0.10,
                        help="Never hold back more than this share of genuine complaints.")
    args = parser.parse_args()

    run_name = args.run
    if run_name is None:
        with open(os.path.join(SAVED_MODELS_DIR, "production_model.json"), encoding="utf-8") as f:
            config = json.load(f)
        run_name = config["department"]["run_name"] if config.get("composite") else config["run_name"]

    print(f"Calibrating {run_name}\n")

    val_logits, val_labels = collect_logits(run_name, "validation")
    temperature = fit_temperature(val_logits, val_labels)
    print(f"Fitted temperature on VALIDATION: T = {temperature:.4f}")
    print("(T > 1 means the model was overconfident and is being softened.)\n")

    test_logits, test_labels = collect_logits(run_name, "test")
    ece_before, before = reliability(test_logits, test_labels, 1.0)
    ece_after, after = reliability(test_logits, test_labels, temperature)

    acc_before = float((test_logits.argmax(1) == test_labels).float().mean())
    acc_after = float(((test_logits / temperature).argmax(1) == test_labels).float().mean())

    print(f"{'bucket':>10s} {'n':>7s} {'conf':>8s} {'acc':>8s}   |  {'n':>7s} {'conf':>8s} {'acc':>8s}")
    print(f"{'':>10s} {'--- before ---':>25s}   |  {'--- after ---':>25s}")
    after_by_bucket = {r["bucket"]: r for r in after}
    for row in before:
        a = after_by_bucket.get(row["bucket"], {})
        print(f"{row['bucket']:>10s} {row['n']:>7d} {row['avg_confidence']:>8.3f} {row['accuracy']:>8.3f}   |  "
              f"{a.get('n', 0):>7d} {a.get('avg_confidence', float('nan')):>8.3f} {a.get('accuracy', float('nan')):>8.3f}")

    print(f"\nExpected calibration error (test): {ece_before:.4f} -> {ece_after:.4f}")
    print(f"Accuracy unchanged, as it must be: {acc_before:.4f} -> {acc_after:.4f}")

    gate = derive_confidence_threshold(
        val_logits, val_labels, temperature,
        target_accuracy=args.target_accuracy, max_flag_rate=args.max_flag_rate,
    )
    print("\nQuality-gate confidence threshold (measured on validation, calibrated):")
    if gate["derived"]:
        print(f"  min_confidence  = {gate['min_confidence']:.2f}")
        print(f"  holds back        {gate['flag_rate']:.2%} of genuine complaints")
        print(f"  those held back are {gate['accuracy_below']:.1%} accurate "
              f"(cap {args.target_accuracy:.0%}), those passed are {gate['accuracy_above']:.1%} accurate")
    else:
        print(f"  min_confidence  = {gate['min_confidence']:.2f} (default - {gate['reason']})")

    with open(CALIBRATION_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "run_name": run_name,
            "temperature": temperature,
            "ece_before": ece_before,
            "ece_after": ece_after,
            "fitted_on": "validation",
            "gate": gate,
        }, f, indent=2)
    print(f"\nWritten to {CALIBRATION_PATH}")


if __name__ == "__main__":
    main()
