# Semantic Analysis

## Status
Complete

## Objective
Provide a supplementary dense vector representation per complaint.
Deliberately minimal scope: spaCy `doc.vector` embeddings only — no
custom embedding pipeline, no sentiment analysis. The downstream
BiLSTM/BiGRU model learns its own contextual embeddings from
`clean_text`/`processed_text` tokens directly; this phase exists purely
to hand off one additional dense signal.

## Inputs
Output of `server.nlp.ner.text_prep.get_clean_text_cased()` — reused directly
rather than introducing a second text-preparation path, since spaCy's
word vectors (unlike NER) are not meaningfully sensitive to case, and
consistency with NER's input was judged more valuable than a
lowercase-specific variant.

## Outputs
`embedding`: a 300-dimensional float vector per complaint (from
`en_core_web_md`), stored in the final CSV as a `|`-delimited string of
floats for portability.

## Implementation Summary
- `server/nlp/semantic/semantic_model.py`:
  - `get_embedding(raw_text)` — runs `get_clean_text_cased()`, then
    `nlp(clean_text_cased).vector.tolist()`. Returns a zero vector
    (length `server.nlp.vocab.vectors_length`) for empty/invalid input.
  - Reuses the same `en_core_web_md` spaCy model already loaded for NER
    (loaded once at import time) rather than loading a second model
    instance.
- `server/nlp/run_full_nlp_pipeline.py` — for the full-dataset batch run,
  embeddings are extracted from the **same spaCy `doc` object** used for
  NER entity extraction (via `server.nlp.pipe()` batching), rather than calling
  `nlp()` a second time per row. This halves spaCy processing time
  compared to calling `get_embedding()` and NER's `extract_entities()`
  independently per row.

## Key Decisions & Rationale
- **Scope limited to `doc.vector` only.** No sentiment analysis, no
  custom/trained embedding layer — the BiLSTM/BiGRU's own embedding
  layer (see `server/nlp/feature_engineering/features.py`, owned by
  Manav/Vishakha) handles contextual learning from raw tokens. This
  phase's embedding is a supplementary, pre-computed signal only.
- **Reused `get_clean_text_cased()` instead of building a second
  text-prep path.** Keeps a single, tested text-preparation function
  shared between NER and Semantic Analysis, per the option flagged in
  `docs/ner.md` / `docs/shared_decisions.md`.
- **Single-pass spaCy optimization for the full batch run.** Given the
  dataset size (~200K rows), calling `nlp()` twice per row (once for
  entities, once for embeddings) would have doubled processing time for
  no benefit, since both come from the same underlying `doc` object.
  Consolidated into one `server.nlp.pipe()` pass in
  `server/nlp/run_full_nlp_pipeline.py`.

## Results / Metrics
Verified on a synthetic test sentence: returned a 300-dim vector with
non-zero float values, as expected for `en_core_web_md`.

Verified against real CFPB data (3-row sample): no errors on messy real
complaint text (redactions, unusual punctuation), all vectors 300-dim
and non-zero.

Ran across the full dataset (199,950 rows) via the single-pass batch
pipeline: completed in ~3,639 seconds (~60 minutes), ~55 rows/second.
No errors during the full run.

## Open Items / TODO
- None outstanding for current scope.

## Changelog
- 2026-09-11 — Full dataset batch run (199,950 rows) completed via
  single-pass spaCy processing shared with NER (see
  `server/nlp/run_full_nlp_pipeline.py`). ~60 minute runtime, no errors.
- 2026-09-11 — `semantic_model.py` implemented and verified on synthetic
  and real CFPB sample data.
- 2026-09-05 — scaffold created
