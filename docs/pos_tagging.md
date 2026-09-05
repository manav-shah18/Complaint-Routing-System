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
- `nlp/pos_tagging/pos_tagger.py`: Implements `tag_pos` and `pos_features`.
- Uses NLTK 3.9.2 (`nltk.pos_tag` with `averaged_perceptron_tagger_eng`).
- Evaluates against unit tests in `nlp/pos_tagging/test_pos_tagger.py`.
- Computes specific ratios for key linguistic markers (JJ*, RB*, NN*, VB*).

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
- 2026-09-05 — Implementation of POS tagging and POS features complete. tests passing.
- 2026-09-05 — scaffold created
