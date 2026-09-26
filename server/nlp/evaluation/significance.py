"""
Is the gap between two models real, or noise?

Why this exists
---------------
The LSTM and GRU runs land within ~0.004 macro-F1 of each other, and their
ranking flips between the validation and test splits. That is exactly the
pattern you get from noise, but "the GRU is better" is easy to assert from a
leaderboard. This script measures whether any difference survives scrutiny.

Two complementary tests:

1. **Bootstrap confidence interval** on the macro-F1 difference. Resample the
   test complaints with replacement 2,000 times and recompute the gap each
   time. If the 95% interval straddles zero, the models are tied.

2. **McNemar's test** on the complaints where the two models disagree. This
   is the right paired test for two classifiers on the same data: it ignores
   the cases both got right or both got wrong, and asks whether the
   disagreements lean one way more than a coin flip would explain.

Usage:
    python -m server.nlp.evaluation.significance --a lstm --b gru
    python -m server.nlp.evaluation.significance --a lstm_multitask --b gru_multitask
"""

import argparse

import numpy as np
import torch
from sklearn.metrics import f1_score

from server.nlp.evaluation.calibrate import collect_logits

N_BOOTSTRAP = 2000
RANDOM_SEED = 42


def predictions(run_name: str):
    logits, labels = collect_logits(run_name, "test")
    return logits.argmax(dim=1).numpy(), labels.numpy()


def bootstrap_difference(pred_a, pred_b, labels, n_iter=N_BOOTSTRAP):
    """95% CI for macro-F1(A) - macro-F1(B), resampling complaints."""
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(labels)
    diffs = np.empty(n_iter)

    for i in range(n_iter):
        idx = rng.integers(0, n, n)
        diffs[i] = (
            f1_score(labels[idx], pred_a[idx], average="macro", zero_division=0)
            - f1_score(labels[idx], pred_b[idx], average="macro", zero_division=0)
        )

    return diffs.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def mcnemar(pred_a, pred_b, labels):
    """
    Returns (a_only_correct, b_only_correct, p_value).

    Exact binomial test on the discordant pairs, which is appropriate when
    the disagreement count is small; no scipy dependency needed beyond the
    normal approximation fallback.
    """
    a_correct = pred_a == labels
    b_correct = pred_b == labels

    a_only = int(np.sum(a_correct & ~b_correct))
    b_only = int(np.sum(~a_correct & b_correct))
    n = a_only + b_only

    if n == 0:
        return a_only, b_only, 1.0

    # Two-sided exact binomial p-value under H0: p = 0.5
    from math import comb

    k = min(a_only, b_only)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return a_only, b_only, min(1.0, 2 * tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="First run name.")
    parser.add_argument("--b", required=True, help="Second run name.")
    args = parser.parse_args()

    pred_a, labels = predictions(args.a)
    pred_b, labels_b = predictions(args.b)
    assert np.array_equal(labels, labels_b), "Runs were evaluated on different data."

    f1_a = f1_score(labels, pred_a, average="macro", zero_division=0)
    f1_b = f1_score(labels, pred_b, average="macro", zero_division=0)

    print(f"Test-split macro-F1")
    print(f"  {args.a:22s} {f1_a:.4f}")
    print(f"  {args.b:22s} {f1_b:.4f}")
    print(f"  observed difference     {f1_a - f1_b:+.4f}\n")

    mean, low, high = bootstrap_difference(pred_a, pred_b, labels)
    print(f"Bootstrap ({N_BOOTSTRAP} resamples) of macro-F1({args.a}) - macro-F1({args.b}):")
    print(f"  mean difference  {mean:+.4f}")
    print(f"  95% interval     [{low:+.4f}, {high:+.4f}]")
    spans_zero = low <= 0 <= high
    print(f"  -> {'straddles zero: NOT significant' if spans_zero else 'excludes zero: significant'}\n")

    a_only, b_only, p = mcnemar(pred_a, pred_b, labels)
    print(f"McNemar's test on disagreements:")
    print(f"  {args.a} right, {args.b} wrong : {a_only}")
    print(f"  {args.b} right, {args.a} wrong : {b_only}")
    print(f"  p-value                        : {p:.4f}")
    print(f"  -> {'no significant difference (p >= 0.05)' if p >= 0.05 else 'significant difference (p < 0.05)'}\n")

    if spans_zero or p >= 0.05:
        print("Conclusion: these two models are statistically tied on this test set.")
        print("Pick between them on other grounds (urgency quality, speed, size).")
    else:
        better = args.a if f1_a > f1_b else args.b
        print(f"Conclusion: {better} is significantly better on this test set.")


if __name__ == "__main__":
    main()
