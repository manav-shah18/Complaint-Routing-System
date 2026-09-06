# NER

## Status
In Progress

## Objective
Extract named entities (organizations, products) from complaint narratives.
DATE and MONEY are explicitly out of scope for this phase — see Key
Decisions.

## Inputs
Output of `nlp/ner/text_prep.py`'s `get_clean_text_cased()` — NOT the raw
narrative (still has PII), and NOT `clean_text` from
`nlp.preprocessing.pipeline.TextPreprocessingPipeline` (that field is
lowercased — owned by preprocessing, not modified here).

## Outputs
List of `{text, label, start, end}` entities per complaint, filtered to
`ORG` and `PRODUCT`.

## Implementation Summary
- `nlp/ner/text_prep.py`: `get_clean_text_cased(text)` — produces
  case-preserved, HTML/redaction/PII-free text for NER. Built entirely
  by importing and composing the real functions from
  `nlp.preprocessing.preprocessing` (the shared building blocks), in the
  same order `TextPreprocessingPipeline` uses, stopping one step earlier
  (before `normalize_case`). No regex or cleaning logic is redefined —
  only imported. `pipeline.py` and `preprocessing.py` are untouched.
- `nlp/ner/ner_model.py`: loads `en_core_web_md` once at import time,
  exposes `extract_entities(clean_text_cased)`, filters to
  `RELEVANT_LABELS = {"ORG", "PRODUCT"}`.
- `notebooks/manual_ner_check.py`: eyeball sanity check (not an
  automated test).

## Key Decisions & Rationale
- **Scoped entirely to `nlp/ner/`, no edits outside it.** `pipeline.py`
  and `preprocessing.py` belong to the preprocessing phase and are owned
  by someone else — not modified here. An earlier attempt at this
  (`nlp/ner/text_cleaner.py`) duplicated HTML/redaction regex from
  scratch and defined a second, colliding `clean_text` function —
  deleted. This version avoids that by importing the real functions from
  `nlp.preprocessing.preprocessing` directly rather than reimplementing
  them, so there's still only one source of truth for the actual
  cleaning logic, even though the orchestration lives in a different
  file. Verified against the real (untouched) `preprocessing.py`: same
  PII scrubbed as the pipeline's own `clean_text`, only case differs.
- **Entity scope limited to ORG and PRODUCT.** DATE/MONEY excluded as
  redundant with preprocessing's own regex-based extraction. PERSON
  excluded to stay consistent with preprocessing's PII-scrubbing intent.
- Order IDs / account / reference numbers are NOT handled by spaCy
  NER — planned as a regex-based extractor, likely to live in
  `docs/information_extraction.md`. Not yet implemented. (Note: Nidhi's
  `nlp/information_extraction/extraction.py` already has a working
  `order_ids` regex — worth reusing rather than duplicating; see
  `docs/shared_decisions.md`.)

## Results / Metrics
Verified on a synthetic test sentence containing two org names and a
product mention:
- Using `get_clean_text_cased()` output: 4 entities detected, including
  correctly cased "Wells Fargo" and "Chase Bank" as ORG.
- Using the pipeline's lowercase `clean_text` (for comparison only, not
  the intended input): only 1 entity detected, and lowercased.
- Confirms the case-preservation approach meaningfully improves recall.

Ran `notebooks/manual_ner_check.py` against the first 20 real CFPB
complaints. Correctly detected real organizations including Wells
Fargo, Chase, Citibank, Experian, Equifax Inc., IRS, Amex, and
Barclaycard — confirms the fix works on real data, not just the
synthetic test sentence. Two additional issues surfaced, both observed
directly rather than theoretical:

- **`contractions.fix("U.S.")` returns `"YOU.S."`** — verified this is a
  bug in the third-party `contractions` library itself (it appears to
  misparse "U.S" as containing a contraction), not in `text_prep.py` or
  `preprocessing.py`'s own logic. Since `expand_contractions()` (called
  by both the shared pipeline and `text_prep.py`) uses this library, the
  artifact exists in `clean_text` too, not just NER's cased text — it's
  just more visible with capitalization preserved (e.g. "YOU S Bank",
  "YOU.S. customers"). Not something to patch inside `nlp/ner/`, since
  the root cause is a shared dependency used by preprocessing's own
  code.
- **Entity spans crossing dash/bullet formatting** — a few entities
  (e.g. `"Chase United Explorer Credit Card - On"`, `"JP Chase offe"`)
  bled across dashes or word-breaks into unrelated text. This looks like
  spaCy's NER struggling with the bullet-point/dash-heavy formatting
  common in CFPB complaints, not something introduced by this project's
  code.

**Known limitation (observed, not theoretical):** ALL-CAPS words in
complaint text (e.g. "URGENT") get mis-tagged as `ORG` by spaCy, which
treats all-caps tokens as acronym-like. CFPB complaints frequently
contain emphasis in caps ("IMMEDIATELY", "FRAUD"), so this will produce
a non-trivial false-positive rate. Not yet mitigated.

## Open Items / TODO
- Run `notebooks/manual_ner_check.py` against a larger real sample and
  record the aggregate all-caps false-positive rate.
- Mitigate the all-caps false-positive issue (filter against a
  common-word list, require multi-token spans, or other approach — not
  yet evaluated).
- **Worth raising with whoever owns `preprocessing.py`**: the
  `contractions.fix("U.S.")` → `"YOU.S."` bug affects their
  `expand_contractions()` step directly, independent of NER. Flagging
  it here since NER's testing is what surfaced it, but the fix (if any)
  belongs in preprocessing's code, not here.
- Investigate whether limiting entity spans, or pre-splitting on
  dash/bullet characters before running spaCy, reduces the
  cross-boundary entity bleed observed above. Not yet attempted.
- **Worth raising with whoever owns `pipeline.py`**: if Semantic
  Analysis also ends up needing case-preserved text, it may be worth
  proposing `clean_text_cased` as an official field on
  `TextPreprocessingPipeline` instead of each phase reimplementing the
  same orchestration. Not assumed or acted on here — just flagging the
  option.
- Decide with Nidhi how NER (`nlp/ner/ner_model.py`) and Information
  Extraction (`nlp/information_extraction/extraction.py`) plug into
  `NLPPipeline` (`nlp/pipeline.py`) — currently `NLPPipeline` calls a
  placeholder `extract_entities()` that returns `[]`, not this module's
  real implementation.

## Changelog
- 2026-09-06 — Ran against real CFPB data (20 complaints): correctly
  detected Wells Fargo, Chase, Citibank, Experian, Equifax Inc., IRS,
  Amex, Barclaycard. Found and traced a `contractions` library bug
  (`"U.S."` → `"YOU.S."`) affecting preprocessing's own
  `expand_contractions()`, not NER's code. Observed entity spans
  bleeding across dash/bullet formatting. Identified that `NLPPipeline`
  currently calls a placeholder instead of this module's real
  `extract_entities()`.
- 2026-09-06 — Rebuilt NER's text preparation entirely within
  `nlp/ner/` (`text_prep.py`), removing all edits to `pipeline.py`/
  `preprocessing.py` from the previous approach. Verified equivalence
  against the real, untouched `preprocessing.py`. Removed duplicate
  `text_cleaner.py`. Documented all-caps false-positive limitation.
- 2026-09-05 — scaffold created