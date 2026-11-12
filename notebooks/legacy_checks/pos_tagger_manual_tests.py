import json
import os
import unittest
import pandas as pd
from pathlib import Path

from server.nlp.pos_tagging.pos_tagger import tag_pos, pos_features

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "pos_regression.json"
DATASET_PATH = Path(__file__).parents[2] / "datasets" / "processed" / "Consumer_Complaints_preprocessed.csv"

class TestPOSTagger(unittest.TestCase):

    def test_known_sentence(self):
        text = "I need my refund immediately"
        tags = tag_pos(text)
        
        # Check specific token tags
        tags_dict = dict(tags)
        self.assertTrue(tags_dict.get("refund", "").startswith("NN"))
        self.assertTrue(tags_dict.get("immediately", "").startswith("RB"))
        self.assertTrue(tags_dict.get("need", "").startswith("VB") or tags_dict.get("need", "").startswith("NN"))
        
        # "need" can be tagged as NN or VBP depending on context in NLTK, but let's check it's one of them
        # Wait, for "I need my refund immediately", "need" should be VBP.
        self.assertTrue(tags_dict.get("need", "").startswith("V"))

    def test_real_complaints_length(self):
        # Load 5 real complaints from the dataset
        if not DATASET_PATH.exists():
            self.skipTest("Dataset not found. Run process_dataset.py first.")
            
        df = pd.read_csv(DATASET_PATH)
        # Drop rows where clean_text is missing
        df = df.dropna(subset=['clean_text'])
        sample_texts = df['clean_text'].head(5).tolist()
        
        for text in sample_texts:
            tokens = str(text).split()
            tags = tag_pos(text)
            self.assertEqual(len(tokens), len(tags), f"Mismatch in token count vs tag count for text: {text}")

    def test_pos_features(self):
        text = "I need my refund immediately. It is urgent and terrible."
        features = pos_features(text)
        
        self.assertIsNotNone(features)
        self.assertIn("adjective_ratio", features)
        self.assertIn("adverb_ratio", features)
        self.assertIn("noun_ratio", features)
        self.assertIn("verb_count", features)
        
        for key in ["adjective_ratio", "adverb_ratio", "noun_ratio"]:
            val = features[key]
            self.assertTrue(0.0 <= val <= 1.0, f"{key} out of bounds: {val}")

    def test_regression_fixture(self):
        if not FIXTURE_PATH.exists():
            self.skipTest("Regression fixture not found. Generate it first.")
            
        with open(FIXTURE_PATH, "r", encoding="utf-8") as f:
            fixture_data = json.load(f)
            
        for item in fixture_data:
            text = item["text"]
            expected_tags = [tuple(tag) for tag in item["tags"]]
            actual_tags = tag_pos(text)
            self.assertEqual(expected_tags, actual_tags, f"Regression failed for text: {text}")

if __name__ == "__main__":
    unittest.main()
