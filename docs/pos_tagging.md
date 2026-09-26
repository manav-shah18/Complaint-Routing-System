# POS Tagging

## Status
Complete

## Objective
Identify parts of speech for words in complaints to aid downstream tasks and extract POS ratios (adjective, adverb, noun, verb) as urgency signals.

## Inputs
`clean_text` output from Preprocessing (post-cleaning, pre-stopword-removal, pre-lemmatization). 

## Outputs
- Token/Tag pairs.
- `pos_features` dict containing `adjective_ratio`, `adverb_ratio`, `noun_ratio`, and `verb_count`.

## Implementation Summary
- `server/nlp/pos_tagging/pos_tagger.py`: Implements `tag_pos` and `pos_features`.
- Uses NLTK (`nltk.pos_tag` with `averaged_perceptron_tagger_eng`).
- Evaluates against unit tests in `notebooks/legacy_checks/pos_tagger_manual_tests.py`
  (moved out of `server/nlp/` during the 2026-09-27 architecture cleanup — it
  predates the `tests/` convention and was never collected by pytest, since
  `pytest.ini` only scans `tests/`) and `tests/test_nlp_pipeline.py`, which is
  the real, currently-running test coverage for POS tagging.
- Computes specific ratios for key linguistic markers (JJ*, RB*, NN*, VB*).
- `server/nlp/linguistic/linguistic.py` is the adapter the **live** pipeline
  (`server/nlp/pipeline.py` → the API → the UI) calls. It now delegates to
  `tag_pos`/`pos_features` above. Until 2026-09-25 it was a placeholder
  that labelled *every* token `"NOUN"`, so the live pipeline produced
  meaningless POS output while the batch/training path was correct —
  see Changelog.
- `extract_linguistic_features()` returns `word_count` and
  `sentence_count` alongside the four POS ratios, and is what populates
  the UI's "Linguistic features" table.

## Key Decisions & Rationale
- **Input Stage Choice**: POS tagging requires grammatical structure (e.g., stopwords and word order) to tag accurately. It reads from `clean_text` rather than the fully processed tokens to ensure high accuracy. (See `docs/shared_decisions.md`)
- **Library Selection**: Used NLTK to align with existing preprocessing stack and avoid introducing spaCy just for tagging.

## Results / Metrics
Sample output from manual sanity check:
- `i/VB | need/VBP | my/PRP$ | refund/NN | immediately/RB`
- `it/PRP | is/VBZ | urgent/JJ | and/CC | terrible/JJ`

## Open Items / TODO
- None

## Changelog
- 2026-09-25 — Replaced the all-`"NOUN"` placeholder in
  `server/nlp/linguistic/linguistic.py` with the real NLTK tagger, so live
  single-complaint predictions now get genuine POS tags.
  `server/nlp/pipeline.py` was also corrected to feed POS tagging `clean_text`
  (grammar preserved) instead of the lemmatized, stopword-stripped
  `processed_text`, matching the input contract this doc always specified.
  Regression tests added asserting the tagger produces more than one
  distinct tag. Also note: `averaged_perceptron_tagger_eng` was not
  actually downloaded on a fresh machine — the guard in `pos_tagger.py`
  checks for `taggers/averaged_perceptron_tagger` (no `_eng` suffix), which
  no longer matches what NLTK 3.9+ loads. Setup instructions in README.md
  now download it explicitly.
- 2026-09-05 — Implementation of POS tagging and POS features complete. tests passing.
- 2026-09-05 — scaffold created
