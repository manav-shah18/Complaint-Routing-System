import pandas as pd

from nlp.preprocessing.pipeline import TextPreprocessingPipeline


# =========================================================
# CONFIGURATION
# =========================================================

DATASET_PATH = "datasets/raw/Consumer_Complaints.csv"

TEXT_COLUMN = "Consumer complaint narrative"

NUMBER_OF_ROWS = 10


# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv(
    DATASET_PATH,
    nrows=NUMBER_OF_ROWS,
)


# =========================================================
# PIPELINE
# =========================================================

pipeline = TextPreprocessingPipeline()


# =========================================================
# TEST DATASET
# =========================================================

print("=" * 80)
print(
    f"TESTING PREPROCESSING ON FIRST {NUMBER_OF_ROWS} "
    "DATASET COMPLAINTS"
)
print("=" * 80)


for index, row in df.iterrows():

    complaint = row[TEXT_COLUMN]

    result = pipeline.process(
        complaint,
        return_stages=False,
    )

    print("\n" + "=" * 80)
    print(f"COMPLAINT {index + 1}")
    print("=" * 80)

    print("\n[ORIGINAL]")
    print(complaint)

    print("\n[PROCESSED]")
    print(result["processed_text"])

    print("\n[EXTRACTED INFORMATION]")
    print(result["extracted_info"])

    print("\n[STATUS]")
    print(result["status"])