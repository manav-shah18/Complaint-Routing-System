import json
import pandas as pd
from pathlib import Path
from server.nlp.pos_tagging.pos_tagger import tag_pos, pos_features

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "pos_regression.json"
DATASET_PATH = Path(__file__).parents[2] / "datasets" / "processed" / "Consumer_Complaints_preprocessed.csv"

def generate_fixture():
    print("Generating regression fixture...")
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=['clean_text'])
    sample_texts = df['clean_text'].head(5).tolist()
    
    fixture_data = []
    for text in sample_texts:
        tags = tag_pos(text)
        fixture_data.append({"text": text, "tags": tags})
        
    with open(FIXTURE_PATH, "w", encoding="utf-8") as f:
        json.dump(fixture_data, f, indent=2)
    print(f"Saved fixture with {len(sample_texts)} sentences to {FIXTURE_PATH}")

def manual_sanity_check():
    print("\n" + "="*80)
    print("MANUAL SANITY CHECK (10 random sentences)")
    print("="*80)
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=['clean_text'])
    sample_texts = df['clean_text'].sample(10, random_state=42).tolist()
    
    for i, text in enumerate(sample_texts, 1):
        tags = tag_pos(text)
        print(f"\n[{i}] {text[:100]}...")
        # Print token/tag pairs side by side
        pairs = " | ".join([f"{token}/{tag}" for token, tag in tags[:10]])
        print(f"Tags (first 10): {pairs}")
        features = pos_features(text)
        print(f"Features: {features}")

if __name__ == "__main__":
    if not FIXTURE_PATH.exists():
        generate_fixture()
    manual_sanity_check()
