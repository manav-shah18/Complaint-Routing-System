# Information Extraction

## Status
Complete

## Objective
Extract structured, supplementary features from complaint narratives —
entity mentions, order IDs, and urgency signals — to support downstream
classification. Deliberately minimal in scope: no relation extraction,
no sentiment analysis, no complex parsing. The BiLSTM/BiGRU model learns
its own contextual signal from `clean_text`/`processed_text` directly;
this phase only adds lightweight, rule-based supplementary columns.

## Inputs
- Raw complaint narrative (`Consumer complaint narrative`) — for entity
  and order ID extraction.
- `clean_text` (from `TextPreprocessingPipeline`) — for urgency keyword
  matching (lowercased, so keyword matching is case-consistent).

## Outputs
Per-complaint flat feature dict / columns:
- `has_org_mention`, `org_count`, `mentioned_orgs`
- `has_order_id`, `order_id_count`, `extracted_order_ids`
- `has_urgency_keyword`, `urgency_keyword_count`, `matched_urgency_keywords`

## Implementation Summary
- `server/nlp/information_extraction/extraction.py`:
  - `extract_entities(text)` — was a placeholder returning `[]`; now
    wraps NER (`server.nlp.ner.text_prep.get_clean_text_cased` +
    `server.nlp.ner.ner_model.extract_entities`). See `docs/ner.md` and
    `docs/shared_decisions.md` for the conflict this replaced.
  - `extract_structured_info(text)` — trimmed to return only
    `order_ids` (regex: `\b(?:order|id)[\s\-:]*#?\d+\b`). Money/date
    extraction removed from here since `preprocessing.py` already
    extracts both with more targeted regex from the raw text —
    duplicating them here was redundant.
- `server/nlp/information_extraction/features.py` (new file, this phase):
  - `extract_entity_features(raw_text)` — flattens NER output into
    `has_org_mention`, `org_count`, `mentioned_orgs`.
  - `extract_order_id_features(raw_text)` — flattens order ID regex
    output into `has_order_id`, `order_id_count`.
  - `extract_urgency_features(clean_text)` — fixed keyword list
    (`URGENCY_KEYWORDS`: fraud, unauthorized, immediately, identity
    theft, stolen, emergency, urgent, lawsuit, lawyer, scam), simple
    substring match against lowercased `clean_text`. No ML, no scoring
    model.
  - `build_feature_row(raw_text, clean_text)` — combines all three into
    one flat dict per complaint.
- `server/nlp/run_full_nlp_pipeline.py` — batch script that runs this (plus
  NER and Semantic Analysis) across the full dataset. See
  `docs/semantic_analysis.md` for the combined batch design.

## Key Decisions & Rationale
- **Scope kept deliberately minimal.** No relation extraction, no
  standalone sentiment analysis, no ML-based urgency scoring — a fixed
  keyword list was judged sufficient as a supplementary signal, since
  the BiLSTM/BiGRU will learn richer contextual urgency cues from the
  text itself.
- **New file (`features.py`) instead of reusing
  `server/nlp/feature_engineering/features.py`.** That file belongs to the ML
  training phase (Manav/Vishakha) — it implements `FeatureEngineer`
  (vocab building, integer sequence conversion, padding for the model's
  embedding layer), which is a different concern entirely from IE's
  flat rule-based features. Confirmed by inspection before writing any
  new code, per the "never edit another phase's files" convention.
  Having two files both named `features.py` in different folders is not
  a conflict — Python resolves them via their full module path
  (`server.nlp.feature_engineering.features` vs.
  `server.nlp.information_extraction.features`).
- **Money/date extraction removed from `extract_structured_info`.**
  Preprocessing already extracts both with more targeted regex from raw
  text; keeping them here was pure duplication.
- **Order ID regex kept as Nidhi's original implementation**, not
  replaced — it was genuinely new functionality, not a placeholder like
  `extract_entities()` was.

## Results / Metrics
Verified on a synthetic test sentence combining an org, order ID, and
urgency keywords — all three feature groups fired correctly together.

Verified against real CFPB data (5-row sample via
`notebooks/legacy_checks/information_extraction_test_real_data.py`, moved out
of `server/nlp/` during the 2026-09-27 architecture cleanup — it was a one-off
manual check, never imported by production code): entity and urgency
features matched expectations; order ID correctly returned `False`/`0`
on all sampled rows (no order-ID-style references present in those
complaints).

Ran across the full dataset (199,950 rows) via
`server/nlp/run_full_nlp_pipeline.py`:
- `has_order_id`: **15 rows** — low, but expected. "Order ID" is a
  retail/e-commerce concept; most CFPB complaints concern loans, credit
  reports, or debt collection, where this phrasing rarely appears. Not a
  bug — confirmed by inspecting the underlying complaint categories.
- `has_urgency_keyword`: **50,221 rows (25.1%)** — a reasonable,
  plausible fraction of complaints containing at least one urgency
  signal word.

## Open Items / TODO
- None outstanding for current scope. If the ML phase finds
  `urgency_keyword_count` too coarse a signal, the keyword list can be
  extended without changing the function contract.

## Changelog
- 2026-09-11 — `features.py` created and tested against real CFPB data
  (5-row sample, then full 199,950-row batch run). Confirmed
  `feature_engineering/features.py` is a separate, unrelated file
  (ML-phase tokenizer/padding logic) before creating this file, avoiding
  a naming/scope collision.
- 2026-09-11 — `extraction.py`'s placeholder `extract_entities()`
  replaced with a real call into NER; `extract_structured_info()`
  trimmed to `order_ids` only. See `docs/shared_decisions.md`.
- 2026-09-05 — scaffold created