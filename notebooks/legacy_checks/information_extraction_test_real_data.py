import pandas as pd
from pathlib import Path

from server.nlp.information_extraction.features import build_feature_row

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "Consumer_Complaints_preprocessed.csv"
)

RAW_COLUMN = "Consumer complaint narrative"
CLEAN_COLUMN = "clean_text"

SAMPLE_SIZE = 5


def main():
    df = pd.read_csv(CSV_PATH, low_memory=False)

    # Only test rows that actually have narrative text.
    df = df[df[RAW_COLUMN].notna() & df[CLEAN_COLUMN].notna()]

    sample = df.sample(n=SAMPLE_SIZE, random_state=42)

    for i, row in sample.iterrows():
        raw_text = row[RAW_COLUMN]
        clean_text = row[CLEAN_COLUMN]

        print("=" * 80)
        print(f"ROW INDEX: {i}")
        print("-" * 80)
        print(f"RAW (first 200 chars): {raw_text[:200]}")
        print("-" * 80)

        features = build_feature_row(raw_text, clean_text)

        for key, value in features.items():
            print(f"{key}: {value}")

        print()


if __name__ == "__main__":
    main()