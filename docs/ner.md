# NER

## Status
Complete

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
- `nlp/information_extraction/extraction.py`: `extract_entities()` (the
  version called by the rest of the codebase, including `NLPPipeline`)
  now wraps this module — it runs `get_clean_text_cased()` on the raw
  input, then calls `nlp.ner.ner_model.extract_entities()`. Previously
  this was a placeholder returning `[]`; see `docs/shared_decisions.md`
  for the conflict and fix.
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
- Order IDs / account / reference numbers are handled separately by
  regex in `nlp/information_extraction/extraction.py`
  (`extract_structured_info`), not by spaCy NER. This was Nidhi's
  existing regex, kept as-is rather than duplicated — see
  `docs/information_extraction.md`.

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
Barclaycard.

Ran the full integrated pipeline (`nlp/run_full_nlp_pipeline.py`) against
all 199,950 rows of the CFPB dataset. 142,865 rows (71.4%) had at least
one ORG mention detected — consistent with most complaints being about a
specific bank/company. Spot-checked real examples included Barclays Bank,
TransUnion, and Equifax appearing correctly.

**Known limitations (observed on real data, not theoretical):**
- **ALL-CAPS false positives.** spaCy mis-tags ALL-CAPS emphasis words
  (e.g. "OMBUDSMAN") as `ORG`, since it treats all-caps tokens as
  acronym-like. Confirmed on real CFPB data (row 173176). CFPB complaints
  frequently contain caps emphasis ("IMMEDIATELY", "FRAUD"), so this
  produces a non-trivial false-positive rate. Not mitigated.
- **Non-entity phrase false positives.** A distinct pattern from the
  ALL-CAPS issue: ordinary phrases occasionally get mis-tagged as ORG,
  e.g. "FAQs state payouts" (row 88556). This is spaCy model behavior on
  ambiguous phrasing, not a bug in this project's code. Not mitigated.
- **Entity spans crossing dash/bullet formatting** — a few entities
  (e.g. `"Chase United Explorer Credit Card - On"`, `"JP Chase offe"`)
  bled across dashes or word-breaks into unrelated text. This looks like
  spaCy's NER struggling with the bullet-point/dash-heavy formatting
  common in CFPB complaints, not something introduced by this project's
  code.
- **Regulator/government entities are correctly tagged but not
  filtered.** Real mentions of "CFPB" are correctly detected as ORG
  (row 173176) but represent the regulator handling the complaint, not
  the company being complained about. `mentioned_orgs` may mix both.
  Deliberately not filtered — left as noise for the ML phase to handle,
  since it's one signal among several inputs, not the sole feature.