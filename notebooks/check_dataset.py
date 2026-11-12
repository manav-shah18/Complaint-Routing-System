import pandas as pd

df = pd.read_csv("datasets/processed/Consumer_Complaints_preprocessed.csv")

print("=" * 60)
print("Dataset Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst 5 rows:")
print(df.head())