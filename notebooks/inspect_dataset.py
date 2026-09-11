import pandas as pd

df = pd.read_csv(
    "datasets/processed/Consumer_Complaints_preprocessed.csv",
    low_memory=False
)

print(df["processed_text"].head(3).tolist())