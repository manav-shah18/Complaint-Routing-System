import pandas as pd
import json
from typing import Union, Dict, Any


def load_csv(filepath: str) -> pd.DataFrame:
    """Load a dataset from a CSV file."""
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        print(f"Error loading CSV from {filepath}: {e}")
        return pd.DataFrame()


def load_json(filepath: str) -> Union[Dict[str, Any], list]:
    """Load a dataset from a JSON file."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading JSON from {filepath}: {e}")
        return {}


def basic_inspection(df: pd.DataFrame) -> dict:
    """Perform basic inspection on a pandas DataFrame."""
    if df.empty:
        return {"error": "DataFrame is empty"}

    return {
        "columns": list(df.columns),
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_dict(),
    }



if __name__ == "__main__":
    filepath = "datasets/raw/Consumer_Complaints.csv"

    df = load_csv(filepath)

    print("\n========== LOADER TEST ==========")

    if df.empty:
        print("Dataset could not be loaded.")
    else:
        print("Dataset loaded successfully.")
        print(f"Shape: {df.shape}")

        print("\nColumns:")
        for column in df.columns:
            print(f" - {column}")

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nBasic inspection:")
        print(basic_inspection(df))

        print("=================================\n")