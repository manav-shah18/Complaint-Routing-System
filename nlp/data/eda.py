import re
import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))



TEXT_COLUMN = "Consumer complaint narrative"


def analyze_structure(df):
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2), 2
        ),
    }


def analyze_missing_values(df):
    missing = df.isnull().sum()

    return {
        "missing_count": missing.to_dict(),
        "missing_percentage": (
            (missing / len(df) * 100).round(2).to_dict()
        ),
    }


def analyze_duplicates(df):
    result = {
        "duplicate_rows": int(df.duplicated().sum())
    }

    if "Complaint ID" in df.columns:
        result["duplicate_complaint_ids"] = int(
            df["Complaint ID"].duplicated().sum()
        )

    if TEXT_COLUMN in df.columns:
        result["duplicate_complaint_narratives"] = int(
            df[TEXT_COLUMN].duplicated().sum()
        )

    return result


def analyze_label_distribution(df, column):
    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}

    counts = df[column].value_counts(dropna=False)

    return {
        "unique_count": int(df[column].nunique(dropna=True)),
        "top_classes": counts.head(20).to_dict(),
        "rare_classes": counts[counts <= 10].to_dict(),
    }


def calculate_text_statistics(df):
    if TEXT_COLUMN not in df.columns:
        return pd.DataFrame()

    text = df[TEXT_COLUMN].fillna("").astype(str)

    stats = pd.DataFrame(index=df.index)

    stats["character_count"] = text.str.len()
    stats["word_count"] = text.str.split().str.len()

    stats["sentence_count"] = text.apply(
        lambda x: len(
            [s for s in re.split(r"[.!?]+", x) if s.strip()]
        )
    )

    return stats


def summarize_text_statistics(text_stats):
    if text_stats.empty:
        return {"error": "No text statistics available"}

    summary = {}

    for column in text_stats.columns:
        values = text_stats[column]

        summary[column] = {
            "minimum": int(values.min()),
            "maximum": int(values.max()),
            "mean": round(float(values.mean()), 2),
            "median": round(float(values.median()), 2),
            "95th_percentile": round(
                float(values.quantile(0.95)), 2
            ),
        }

    return summary


def analyze_text_noise(df):
    if TEXT_COLUMN not in df.columns:
        return {"error": f"Column '{TEXT_COLUMN}' not found"}

    text = df[TEXT_COLUMN].fillna("").astype(str)

    return {
        "html": int(
            text.str.contains(r"<[^>]+>", regex=True).sum()
        ),
        "urls": int(
            text.str.contains(
                r"https?://|www.",
                case=False,
                regex=True
            ).sum()
        ),
        "emails": int(
            text.str.contains(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                regex=True
            ).sum()
        ),
        "phone_numbers": int(
            text.str.contains(r"\b\d{10,}\b", regex=True).sum()
        ),
        "numbers": int(
            text.str.contains(r"\d", regex=True).sum()
        ),
        "emojis": int(
            text.str.contains(
                r"[\U0001F300-\U0001FAFF]",
                regex=True
            ).sum()
        ),
        "repeated_punctuation": int(
            text.str.contains(
                r"[!?.,]{2,}",
                regex=True
            ).sum()
        ),
        "all_caps": int(
            text.apply(
                lambda x: x.isupper()
                and any(c.isalpha() for c in x)
            ).sum()
        ),
        "multiple_spaces": int(
            text.str.contains(r"\s{2,}", regex=True).sum()
        ),
        "contractions": int(
            text.str.contains(
                r"\b\w+['’]\w+\b",
                regex=True
            ).sum()
        ),
    }


def run_eda(df):
    if df.empty:
        return {"error": "DataFrame is empty"}

    text_stats = calculate_text_statistics(df)

    return {
        "structure": analyze_structure(df),
        "missing_values": analyze_missing_values(df),
        "duplicates": analyze_duplicates(df),

        "product_distribution": analyze_label_distribution(
            df, "Product"
        ),

        "issue_distribution": analyze_label_distribution(
            df, "Issue"
        ),

        "sub_issue_distribution": analyze_label_distribution(
            df, "Sub-issue"
        ),

        "text_statistics": summarize_text_statistics(
            text_stats
        ),

        "text_noise": analyze_text_noise(df),
    }


if __name__ == "__main__":
    from loader import load_csv

    filepath = "datasets/raw/Consumer_Complaints.csv"

    df = load_csv(filepath)
    results = run_eda(df)

    print("\n" + "=" * 60)
    print("             CUSTOMER COMPLAINT EDA")
    print("=" * 60)

    print("\n[1] DATASET STRUCTURE")
    print("-" * 40)

    structure = results["structure"]

    print(f"Rows: {structure['rows']}")
    print(f"Columns: {structure['columns']}")
    print(f"Memory: {structure['memory_usage_mb']} MB")

    print("\nColumns:")
    for column in structure["column_names"]:
        print(f"  - {column}")

    print("\nData Types:")
    for column, dtype in structure["data_types"].items():
        print(f"  {column}: {dtype}")

    print("\n[2] MISSING VALUES")
    print("-" * 40)

    missing = results["missing_values"]

    for column in missing["missing_count"]:
        print(
            f"{column}: "
            f"{missing['missing_count'][column]} "
            f"({missing['missing_percentage'][column]}%)"
        )

    print("\n[3] DUPLICATES")
    print("-" * 40)

    duplicates = results["duplicates"]

    print(
        f"Duplicate rows: "
        f"{duplicates['duplicate_rows']}"
    )

    print(
        f"Duplicate Complaint IDs: "
        f"{duplicates.get('duplicate_complaint_ids', 0)}"
    )

    print(
        f"Duplicate narratives: "
        f"{duplicates.get('duplicate_complaint_narratives', 0)}"
    )

    for name, key in [
        ("PRODUCT", "product_distribution"),
        ("ISSUE", "issue_distribution"),
        ("SUB-ISSUE", "sub_issue_distribution"),
    ]:
        print(f"\n[4] {name} DISTRIBUTION")
        print("-" * 40)

        distribution = results[key]

        print(
            f"Unique classes: "
            f"{distribution['unique_count']}"
        )

        print("\nTop 20:")
        for label, count in distribution["top_classes"].items():
            print(f"  {label}: {count}")

        print(
            f"\nRare classes (<=10): "
            f"{len(distribution['rare_classes'])}"
        )

    print("\n[7] COMPLAINT TEXT STATISTICS")
    print("-" * 40)

    for metric, values in results["text_statistics"].items():
        print(f"\n{metric}")

        print(f"  Minimum: {values['minimum']}")
        print(f"  Maximum: {values['maximum']}")
        print(f"  Mean: {values['mean']}")
        print(f"  Median: {values['median']}")
        print(
            f"  95th percentile: "
            f"{values['95th_percentile']}"
        )

    print("\n[8] TEXT NOISE")
    print("-" * 40)

    for category, count in results["text_noise"].items():
        print(f"{category}: {count}")

    print("\n" + "=" * 60)
    print("                  EDA COMPLETE")
    print("=" * 60)