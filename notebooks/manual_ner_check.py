"""
Manual sanity check for NER output — eyeball only, not an automated test.
Lives in notebooks/ per CLAUDE.md folder map.
"""

import pandas as pd

from server.nlp.ner.text_prep import get_clean_text_cased
from server.nlp.ner.ner_model import extract_entities

df = pd.read_csv(
    "datasets/processed/Consumer_Complaints_preprocessed.csv",
    low_memory=False,
)

sample = df["Consumer complaint narrative"].dropna().head(20)

for idx, complaint in enumerate(sample, start=1):
    print("=" * 80)
    print(f"Complaint {idx}")

    cased = get_clean_text_cased(complaint)

    print("\nCase-preserved text (nlp.ner.text_prep):\n")
    print(cased)

    print("\nExtracted Entities:\n")

    entities = extract_entities(cased)

    if not entities:
        print("No entities found.")
    else:
        for entity in entities:
            print(entity)