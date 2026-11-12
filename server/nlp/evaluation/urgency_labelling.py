"""
Tooling to get REAL urgency labels - the one gap no script can close alone.

The problem this addresses
--------------------------
Every urgency number this project reports (test macro-F1 0.8824) measures
agreement with the keyword heuristic in nlp/labels/taxonomy.py, not whether
the urgency is actually right. There is no human-verified urgency label in
the CFPB data, so the model and the "ground truth" it is scored against come
from the same rule. A model could score 1.0 and still be useless.

Only a person reading complaints can break that circularity. This module
does the two halves a machine can do:

  sample  - draw a stratified sample to label (balanced across the heuristic's
            own classes, so the rare High cases are properly represented
            rather than swamped by Low)
  score   - once the labels come back, measure the heuristic AND the model
            against them, and report both

Usage:
    python -m server.nlp.evaluation.urgency_labelling sample --n 300
    # ... a human fills in the `human_urgency` column ...
    python -m server.nlp.evaluation.urgency_labelling score --file datasets/urgency_labels.csv

Guidance for whoever labels (keep it consistent, that matters more than
being clever):
    High   - money already lost, fraud/identity theft in progress, account
             frozen, legal action, or anything where a day of delay makes it
             materially worse.
    Medium - a real problem with a deadline or financial consequence, but not
             escalating hour by hour.
    Low    - information requests, historical disputes, general dissatisfaction.
"""

import argparse
import os

import pandas as pd

from server.nlp.labels import taxonomy

TEST_CSV = "datasets/test/complaints_test.csv"
DEFAULT_OUTPUT = "datasets/urgency_labels.csv"
RANDOM_SEED = 42


def build_sample(n: int, output: str) -> None:
    """
    Stratified sample across the heuristic's urgency classes.

    Deliberately NOT proportional: the heuristic calls ~74% of complaints
    Low, so a proportional sample would contain barely any High cases - the
    exact ones worth checking. Equal-sized strata give each class enough rows
    to measure.
    """
    df = pd.read_csv(TEST_CSV)
    per_class = max(1, n // len(taxonomy.URGENCY_LEVELS))

    chunks = []
    for level in taxonomy.URGENCY_LEVELS:
        subset = df[df["urgency"] == level]
        take = min(per_class, len(subset))
        if take < per_class:
            print(f"  note: only {len(subset)} complaints available for urgency={level}")
        chunks.append(subset.sample(n=take, random_state=RANDOM_SEED))

    sample = pd.concat(chunks).sample(frac=1, random_state=RANDOM_SEED)  # shuffle

    # The heuristic's own answer is hidden from the labeller on purpose -
    # seeing it first would anchor their judgement and defeat the exercise.
    out = pd.DataFrame({
        "Complaint ID": sample["Complaint ID"],
        "complaint_text": sample["processed_text"],
        "human_urgency": "",
    })

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    out.to_csv(output, index=False)

    print(f"Wrote {len(out)} complaints to {output}")
    print("Fill in the `human_urgency` column with Low / Medium / High, then run:")
    print(f"    python -m server.nlp.evaluation.urgency_labelling score --file {output}")
    print("\nThe heuristic's own label is deliberately not included, so it cannot anchor you.")


def load_human_labels(label_file: str) -> pd.DataFrame:
    """
    Reads a hand-labelled file with `human_urgency` normalised to Low/Medium/High.

    Blank cells become None (not labelled yet). Any unrecognised value stops
    with the offending row numbers, so a typo can't silently drop a label.
    Extra columns a labeller added (notes etc.) are ignored.
    """
    labels = pd.read_csv(label_file, dtype={"human_urgency": str}, keep_default_na=False)
    labels = labels[["Complaint ID", "complaint_text", "human_urgency"]].copy()

    normalised, bad_rows = [], []
    for i, value in enumerate(labels["human_urgency"]):
        try:
            normalised.append(taxonomy.normalize_urgency_label(value))
        except ValueError:
            normalised.append(None)
            bad_rows.append(f"row {i + 2}: {value!r}")  # +2 = header line + 1-based
    if bad_rows:
        raise SystemExit(
            f"Unrecognised urgency labels in {label_file} - fix these and re-run:\n  "
            + "\n  ".join(bad_rows)
            + f"\nAccepted: {', '.join(taxonomy.URGENCY_LEVELS)} (any case) or L / M / H; blank = not labelled."
        )

    labels["human_urgency"] = normalised
    duplicated = labels["Complaint ID"].duplicated()
    if duplicated.any():
        raise SystemExit(f"Duplicate Complaint IDs in {label_file}: {labels['Complaint ID'][duplicated].tolist()}")
    return labels


def score(label_file: str) -> None:
    """Compare the heuristic (and optionally the model) against human labels."""
    from sklearn.metrics import accuracy_score, classification_report

    labels = load_human_labels(label_file)
    labelled = labels[labels["human_urgency"].notna()]

    if labelled.empty:
        raise SystemExit(
            f"No valid labels found in {label_file}. "
            f"Fill `human_urgency` with one of: {', '.join(taxonomy.URGENCY_LEVELS)}."
        )
    print(f"{len(labelled)} of {len(labels)} rows labelled.\n")

    test = pd.read_csv(TEST_CSV)
    merged = labelled.merge(
        test[["Complaint ID", "urgency", "processed_text"]], on="Complaint ID", how="left"
    )

    human = merged["human_urgency"].str.strip()
    heuristic = merged["urgency"]

    print("=== Keyword heuristic vs HUMAN labels ===")
    print(f"Accuracy: {accuracy_score(human, heuristic):.4f}\n")
    print(classification_report(human, heuristic, zero_division=0))
    print(
        "This is the number that actually says whether the urgency labels mean\n"
        "anything. If it is poor, every model urgency score in docs/evaluation.md\n"
        "is measuring agreement with a bad rule."
    )

    try:
        from server.nlp.prediction.service import ComplaintRoutingService

        service = ComplaintRoutingService()
        if not service.multi_task:
            print("\n(Loaded model has no urgency head - skipping model comparison.)")
            return

        predicted = [service.predict(text)["urgency"] for text in merged["processed_text"].fillna("")]
        print("\n=== Model vs HUMAN labels ===")
        print(f"Accuracy: {accuracy_score(human, predicted):.4f}\n")
        print(classification_report(human, predicted, zero_division=0))
    except Exception as exc:  # noqa: BLE001 - the heuristic comparison is the point
        print(f"\n(Could not run the model comparison: {exc})")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    sample_cmd = sub.add_parser("sample", help="Draw a stratified sample to label by hand.")
    sample_cmd.add_argument("--n", type=int, default=300)
    sample_cmd.add_argument("--output", default=DEFAULT_OUTPUT)

    score_cmd = sub.add_parser("score", help="Score the heuristic and model against human labels.")
    score_cmd.add_argument("--file", default=DEFAULT_OUTPUT)

    args = parser.parse_args()
    if args.command == "sample":
        build_sample(args.n, args.output)
    else:
        score(args.file)


if __name__ == "__main__":
    main()
