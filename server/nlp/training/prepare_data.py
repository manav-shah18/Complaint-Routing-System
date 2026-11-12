"""
Turns the 1.9GB NLP handoff CSV into trainable, versioned artifacts:
- Stratified train/validation/test split CSVs (department, urgency labels attached).
- Cached (N, 300) float32 .npy arrays of the parsed spaCy embedding column, one per split.
- A vocabulary built from the TRAIN split's processed_text only (nlp/feature_engineering/features.py).
- Class weights (department, urgency) for the loss function, from the TRAIN split only.

Run once: `python -m server.nlp.training.prepare_data`

Why not just load the CSV straight into a Dataset at train time: it's 1.9GB
and re-parsing the pipe-delimited embedding strings or re-tokenizing text on
every epoch/run would be wasteful. This script does that work exactly once.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy
from server.nlp.word_embeddings.embedding_utils import parse_embedding_column

SOURCE_CSV = "datasets/processed/Consumer_Complaints_nlp_final.csv"
SPLIT_DIRS = {"train": "datasets/train", "validation": "datasets/validation", "test": "datasets/test"}
SAVED_MODELS_DIR = "server/nlp/saved_models"

VOCAB_SIZE = 20000
MAX_SEQ_LEN_PERCENTILE = 0.95  # picked from the actual train-split token-count distribution, not guessed
RANDOM_STATE = 42

USE_COLS = [
    "Complaint ID",
    "Product",
    "Issue",
    "Sub-issue",
    "processed_text",
    "embedding",
    "has_urgency_keyword",
    "urgency_keyword_count",
]


def load_source() -> pd.DataFrame:
    print(f"Loading {SOURCE_CSV} (usecols only, to avoid materializing the raw narrative/extracted-* columns)...")
    df = pd.read_csv(SOURCE_CSV, usecols=USE_COLS, low_memory=False)
    print(f"  loaded {len(df):,} rows")

    before = len(df)
    df = df[df["processed_text"].notna() & (df["processed_text"].str.strip() != "")]
    dropped = before - len(df)
    if dropped:
        print(f"  dropped {dropped:,} rows with empty/null processed_text")

    return df


def attach_labels(df: pd.DataFrame) -> pd.DataFrame:
    unmapped = set(df["Product"].unique()) - set(taxonomy.PRODUCT_TO_DEPARTMENT.keys())
    if unmapped:
        raise ValueError(f"Unmapped Product values found in data: {unmapped}")
    df["department"] = df["Product"].map(taxonomy.PRODUCT_TO_DEPARTMENT)

    df["urgency"] = [
        taxonomy.compute_urgency_label(issue, sub_issue, bool(has_kw), int(kw_count))
        for issue, sub_issue, has_kw, kw_count in zip(
            df["Issue"].fillna(""),
            df["Sub-issue"].fillna(""),
            df["has_urgency_keyword"],
            df["urgency_keyword_count"],
        )
    ]
    return df


def stratified_split(df: pd.DataFrame):
    train_df, temp_df = train_test_split(
        df, test_size=0.20, stratify=df["department"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["department"], random_state=RANDOM_STATE
    )
    return train_df, val_df, test_df


def report_split_balance(train_df, val_df, test_df, full_df):
    print("\nDepartment proportion by split (should track the full-dataset column within ~1%):")
    full_pct = full_df["department"].value_counts(normalize=True)
    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        split_pct = split_df["department"].value_counts(normalize=True)
        print(f"  {name} (n={len(split_df):,}):")
        for dept in taxonomy.DEPARTMENTS:
            print(f"    {dept:38s} full={full_pct.get(dept, 0):.3f}  {name}={split_pct.get(dept, 0):.3f}")


def save_split(name: str, split_df: pd.DataFrame):
    out_dir = SPLIT_DIRS[name]
    os.makedirs(out_dir, exist_ok=True)

    slim_cols = ["Complaint ID", "processed_text", "department", "urgency", "Issue", "Sub-issue"]
    csv_path = os.path.join(out_dir, f"complaints_{name}.csv")
    split_df[slim_cols].to_csv(csv_path, index=False)
    print(f"  wrote {csv_path} ({len(split_df):,} rows)")

    embeddings = parse_embedding_column(split_df["embedding"])
    npy_path = os.path.join(out_dir, f"embeddings_{name}.npy")
    np.save(npy_path, embeddings)
    print(f"  wrote {npy_path} {embeddings.shape}")


def build_and_save_vocab(train_df: pd.DataFrame) -> int:
    token_lists = train_df["processed_text"].str.split().tolist()

    lengths = np.array([len(t) for t in token_lists])
    max_seq_len = int(np.quantile(lengths, MAX_SEQ_LEN_PERCENTILE))
    print(
        f"\nToken length stats (train split): mean={lengths.mean():.1f} "
        f"median={np.median(lengths):.0f} {int(MAX_SEQ_LEN_PERCENTILE*100)}th pct={max_seq_len} max={lengths.max()}"
    )

    fe = FeatureEngineer(vocab_size=VOCAB_SIZE, max_sequence_length=max_seq_len)
    fe.build_vocab(token_lists)
    print(f"  built vocab: {len(fe.vocab):,} tokens (cap {VOCAB_SIZE:,}), max_sequence_length={max_seq_len}")

    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    fe.save_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json"))
    return max_seq_len


def compute_and_save_class_weights(train_df: pd.DataFrame):
    def inverse_freq_weights(series: pd.Series, index_map: dict) -> list:
        counts = series.value_counts()
        n_classes = len(index_map)
        total = len(series)
        weights = [0.0] * n_classes
        for label, idx in index_map.items():
            count = counts.get(label, 0)
            weights[idx] = total / (n_classes * count) if count > 0 else 0.0
        return weights

    dept_weights = inverse_freq_weights(train_df["department"], taxonomy.department_to_index)
    urgency_weights = inverse_freq_weights(train_df["urgency"], taxonomy.urgency_to_index)

    print(f"\nDepartment class weights (train split): {dict(zip(taxonomy.DEPARTMENTS, [round(w, 3) for w in dept_weights]))}")
    print(f"Urgency class weights (train split): {dict(zip(taxonomy.URGENCY_LEVELS, [round(w, 3) for w in urgency_weights]))}")

    with open(os.path.join(SAVED_MODELS_DIR, "class_weights.json"), "w", encoding="utf-8") as f:
        json.dump({"department": dept_weights, "urgency": urgency_weights}, f, indent=2)


def main():
    df = load_source()
    df = attach_labels(df)

    train_df, val_df, test_df = stratified_split(df)
    report_split_balance(train_df, val_df, test_df, df)

    print("\nSaving splits...")
    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        save_split(name, split_df)

    max_seq_len = build_and_save_vocab(train_df)
    compute_and_save_class_weights(train_df)

    with open(os.path.join(SAVED_MODELS_DIR, "prepare_data_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_rows": len(train_df),
                "validation_rows": len(val_df),
                "test_rows": len(test_df),
                "max_sequence_length": max_seq_len,
                "vocab_size_cap": VOCAB_SIZE,
                "random_state": RANDOM_STATE,
                "departments": taxonomy.DEPARTMENTS,
                "urgency_levels": taxonomy.URGENCY_LEVELS,
            },
            f,
            indent=2,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
