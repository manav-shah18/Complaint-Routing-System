import pandas as pd
from pathlib import Path

from server.nlp.preprocessing.pipeline import TextPreprocessingPipeline


# =========================================================
# PATHS
# =========================================================

# This file now lives one level deeper (server/nlp/preprocessing/ instead of
# nlp/preprocessing/), so parents[3] rather than parents[2] reaches project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "Consumer_Complaints.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "Consumer_Complaints_preprocessed.csv"
)


# =========================================================
# SETTINGS
# =========================================================

TEXT_COLUMN = "Consumer complaint narrative"


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 80)
    print("PHASE 3 - FULL DATASET PREPROCESSING")
    print("=" * 80)

    print("\nLoading dataset...")

    df = pd.read_csv(INPUT_PATH)

    print(f"Rows loaded: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    # -----------------------------------------------------
    # Validate text column
    # -----------------------------------------------------

    if TEXT_COLUMN not in df.columns:

        raise ValueError(
            f"Required column not found: {TEXT_COLUMN}"
        )

    # -----------------------------------------------------
    # Create pipeline
    # -----------------------------------------------------

    pipeline = TextPreprocessingPipeline()

    # -----------------------------------------------------
    # Storage
    # -----------------------------------------------------

    processed_texts = []
    clean_texts = []
    statuses = []

    extracted_money = []
    extracted_dates = []
    extracted_emails = []
    extracted_urls = []
    extracted_phones = []

    # -----------------------------------------------------
    # Process rows
    # -----------------------------------------------------

    total_rows = len(df)

    for index, complaint in enumerate(
        df[TEXT_COLUMN],
        start=1,
    ):

        result = pipeline.process(
            complaint,
            return_stages=False,
        )

        processed_texts.append(
            result["processed_text"]
        )

        clean_texts.append(
            result["clean_text"]
        )

        statuses.append(
            result["status"]
        )

        extracted = result["extracted_info"]

        extracted_money.append(
            extracted["money"]
        )

        extracted_dates.append(
            extracted["dates"]
        )

        extracted_emails.append(
            extracted["emails"]
        )

        extracted_urls.append(
            extracted["urls"]
        )

        extracted_phones.append(
            extracted["phone_numbers"]
        )

        # -------------------------------------------------
        # Progress
        # -------------------------------------------------

        if index % 10000 == 0 or index == total_rows:

            print(
                f"Processed {index:,} / {total_rows:,}"
            )

    # =====================================================
    # ADD RESULTS TO DATAFRAME
    # =====================================================

    df["clean_text"] = clean_texts
    df["processed_text"] = processed_texts

    df["preprocessing_status"] = statuses

    # Store extracted information as strings so that
    # the CSV remains portable for later stages.

    df["extracted_money"] = [
        " | ".join(values)
        for values in extracted_money
    ]

    df["extracted_dates"] = [
        " | ".join(values)
        for values in extracted_dates
    ]

    df["extracted_emails"] = [
        " | ".join(values)
        for values in extracted_emails
    ]

    df["extracted_urls"] = [
        " | ".join(values)
        for values in extracted_urls
    ]

    df["extracted_phone_numbers"] = [
        " | ".join(values)
        for values in extracted_phones
    ]

    # =====================================================
    # CREATE OUTPUT DIRECTORY
    # =====================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =====================================================
    # SAVE
    # =====================================================

    print("\nSaving processed dataset...")

    df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # =====================================================
    # SUMMARY
    # =====================================================

    successful = (
        df["preprocessing_status"]
        == "success"
    ).sum()

    empty = (
        df["preprocessing_status"]
        .str.startswith("empty")
    ).sum()

    failed = (
        ~df["preprocessing_status"]
        .isin(["success"])
        & ~df["preprocessing_status"]
        .str.startswith("empty")
    ).sum()

    print("\n" + "=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)

    print(f"\nTotal rows: {len(df):,}")
    print(f"Successful: {successful:,}")
    print(f"Empty:      {empty:,}")
    print(f"Failed:     {failed:,}")

    print(
        f"\nSaved to:\n{OUTPUT_PATH}"
    )

    print("=" * 80)


if __name__ == "__main__":
    main()