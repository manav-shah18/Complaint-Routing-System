"""
Full-dataset NLP batch pipeline for ML handoff.

Runs preprocessing, NER, information extraction, and semantic embeddings
across the entire CFPB dataset, producing the final structured dataset
for Manav and Vishakha's BiLSTM/BiGRU training.

Optimized to call spaCy only once per row (via nlp.pipe() batching),
extracting both entities and embeddings from the same doc object,
instead of processing each row's text twice.
"""

import time
import pandas as pd
from pathlib import Path

import spacy

from server.nlp.preprocessing.pipeline import TextPreprocessingPipeline
from server.nlp.ner.text_prep import get_clean_text_cased
from server.nlp.ner.ner_model import RELEVANT_LABELS
from server.nlp.information_extraction.extraction import extract_structured_info
from server.nlp.information_extraction.features import URGENCY_KEYWORDS


# =========================================================
# PATHS
# =========================================================

# This file now lives one level deeper (server/nlp/ instead of nlp/), so one
# more .parent than before is needed to reach the actual project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "Consumer_Complaints_preprocessed.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "Consumer_Complaints_nlp_final.csv"
)

RAW_COLUMN = "Consumer complaint narrative"
CLEAN_COLUMN = "clean_text"

BATCH_SIZE = 200  # rows per spaCy nlp.pipe() batch


# =========================================================
# LOAD SPACY ONCE
# =========================================================

nlp = spacy.load("en_core_web_md")


# =========================================================
# SINGLE-PASS SPACY: entities + embedding from ONE doc
# =========================================================

def process_spacy_batch(cased_texts: list[str]):
    """
    Run spaCy once per text via nlp.pipe(), extracting both entities
    and embeddings from the same doc object.

    Returns
    -------
    list of (orgs: list[str], embedding: list[float])
    """
    results = []

    for doc in nlp.pipe(cased_texts, batch_size=BATCH_SIZE):
        orgs = [ent.text for ent in doc.ents if ent.label_ in RELEVANT_LABELS]
        embedding = doc.vector.tolist() if doc.text.strip() else [0.0] * nlp.vocab.vectors_length
        results.append((orgs, embedding))

    return results


# =========================================================
# URGENCY KEYWORDS (regex-free, simple substring match)
# =========================================================

def get_urgency_features(clean_text: str) -> dict:
    if not clean_text:
        return {"has_urgency_keyword": False, "urgency_keyword_count": 0, "matched_keywords": []}

    text_lower = clean_text.lower()
    matched = [kw for kw in URGENCY_KEYWORDS if kw in text_lower]

    return {
        "has_urgency_keyword": len(matched) > 0,
        "urgency_keyword_count": len(matched),
        "matched_keywords": matched,
    }


# =========================================================
# MAIN
# =========================================================

def main(limit: int | None = None, timing_test: bool = False):

    print("=" * 80)
    print("FULL NLP PIPELINE - NER + IE + SEMANTIC EMBEDDINGS")
    print("=" * 80)

    print("\nLoading dataset...")
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    df = df[df[RAW_COLUMN].notna()].reset_index(drop=True)

    if limit:
        df = df.head(limit)

    total_rows = len(df)
    print(f"Rows to process: {total_rows:,}")

    start_time = time.time()

    # -----------------------------------------------------
    # Step 1: case-preserved text prep for NER/embeddings
    # -----------------------------------------------------

    print("\nPreparing case-preserved text for NER/embeddings...")
    cased_texts = [get_clean_text_cased(t) for t in df[RAW_COLUMN]]

    # -----------------------------------------------------
    # Step 2: single-pass spaCy (entities + embeddings)
    # -----------------------------------------------------

    print("Running spaCy (entities + embeddings) in batches...")
    spacy_results = process_spacy_batch(cased_texts)

    org_lists = [r[0] for r in spacy_results]
    embeddings = [r[1] for r in spacy_results]

    # -----------------------------------------------------
    # Step 3: order ID + urgency features (fast, regex-based)
    # -----------------------------------------------------

    print("Extracting order IDs and urgency keywords...")

    order_id_lists = []
    urgency_features = []

    clean_text_col = df[CLEAN_COLUMN] if CLEAN_COLUMN in df.columns else df[RAW_COLUMN]

    for raw_text, clean_text in zip(df[RAW_COLUMN], clean_text_col):
        structured = extract_structured_info(raw_text)
        order_id_lists.append(structured.get("order_ids", []))
        urgency_features.append(get_urgency_features(str(clean_text) if pd.notna(clean_text) else ""))

    # -----------------------------------------------------
    # Step 4: assemble output columns
    # -----------------------------------------------------

    print("Assembling final columns...")

    df["has_org_mention"] = [len(orgs) > 0 for orgs in org_lists]
    df["org_count"] = [len(orgs) for orgs in org_lists]
    df["mentioned_orgs"] = [" | ".join(orgs) for orgs in org_lists]

    df["has_order_id"] = [len(ids) > 0 for ids in order_id_lists]
    df["order_id_count"] = [len(ids) for ids in order_id_lists]
    df["extracted_order_ids"] = [" | ".join(ids) for ids in order_id_lists]

    df["has_urgency_keyword"] = [f["has_urgency_keyword"] for f in urgency_features]
    df["urgency_keyword_count"] = [f["urgency_keyword_count"] for f in urgency_features]
    df["matched_urgency_keywords"] = [" | ".join(f["matched_keywords"]) for f in urgency_features]

    # Store embedding as a delimited string of floats (portable in CSV).
    df["embedding"] = [
        " | ".join(str(x) for x in vec)
        for vec in embeddings
    ]

    elapsed = time.time() - start_time

    print(f"\nProcessed {total_rows:,} rows in {elapsed:.1f} seconds")
    print(f"Rate: {total_rows / elapsed:.1f} rows/second")

    if timing_test:
        est_full_seconds = (200_000 / total_rows) * elapsed
        print(f"\nEstimated time for full 200,000 rows: {est_full_seconds / 60:.1f} minutes")
        print("(Timing test only — output NOT saved)")
        return

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    print(f"\nSaving to {OUTPUT_PATH}...")
    df.to_csv(OUTPUT_PATH, index=False)
    print("Done.")


if __name__ == "__main__":
    # Timing test mode: run on 1,000 rows first, don't save.
    main(limit=None, timing_test=False)