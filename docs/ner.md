# NER

## Status
Complete

## Objective
Extract named entities (organizations, products) from complaint narratives.
DATE and MONEY are explicitly out of scope for this phase — see Key
Decisions.

## Inputs
Output of `server/nlp/ner/text_prep.py`'s `get_clean_text_cased()` — NOT the raw
narrative (still has PII), and NOT `clean_text` from
`server.nlp.preprocessing.pipeline.TextPreprocessingPipeline` (that field is
lowercased — owned by preprocessing, not modified here).

## Outputs
List of `{text, label, start, end}` entities per complaint, filtered to
`ORG` and `PRODUCT`.

## Implementation Summary
- `server/nlp/ner/text_prep.py`: `get_clean_text_cased(text)` — produces
  case-preserved, HTML/redaction/PII-free text for NER. Built entirely
  by importing and composing the real functions from
  `server.nlp.preprocessing.preprocessing` (the shared building blocks), in the
  same order `TextPreprocessingPipeline` uses, stopping one step earlier
  (before `normalize_case`). No regex or cleaning logic is redefined —
  only imported. `pipeline.py` and `preprocessing.py` are untouched.
- `server/nlp/ner/ner_model.py`: loads `en_core_web_md` once at import time,
  exposes `extract_entities(clean_text_cased)`, filters to
  `RELEVANT_LABELS = {"ORG", "PRODUCT"}`.
- `server/nlp/information_extraction/extraction.py`: `extract_entities()` (the
  version called by the rest of the codebase, including `NLPPipeline`)
  now wraps this module — it runs `get_clean_text_cased()` on the raw
  input, then calls `server.nlp.ner.ner_model.extract_entities()`. Previously
  this was a placeholder returning `[]`; see `docs/shared_decisions.md`
  for the conflict and fix.
- `notebooks/manual_ner_check.py`: eyeball sanity check (not an
  automated test).

## Key Decisions & Rationale
- **Scoped entirely to `server/nlp/ner/`, no edits outside it.** `pipeline.py`
  and `preprocessing.py` belong to the preprocessing phase and are owned
  by someone else — not modified here. An earlier attempt at this
  (`server/nlp/ner/text_cleaner.py`) duplicated HTML/redaction regex from
  scratch and defined a second, colliding `clean_text` function —
  deleted. This version avoids that by importing the real functions from
  `server.nlp.preprocessing.preprocessing` directly rather than reimplementing
  them, so there's still only one source of truth for the actual
  cleaning logic, even though the orchestration lives in a different
  file. Verified against the real (untouched) `preprocessing.py`: same
  PII scrubbed as the pipeline's own `clean_text`, only case differs.
- **Entity scope limited to ORG and PRODUCT.** DATE/MONEY excluded as
  redundant with preprocessing's own regex-based extraction. PERSON
  excluded to stay consistent with preprocessing's PII-scrubbing intent.
- Order IDs / account / reference numbers are handled separately by
  regex in `server/nlp/information_extraction/extraction.py`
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

Ran the full integrated pipeline (`server/nlp/run_full_nlp_pipeline.py`) against
all 199,950 rows of the CFPB dataset. 142,865 rows (71.4%) had at least
one ORG mention detected — consistent with most complaints being about a
specific bank/company. Spot-checked real examples included Barclays Bank,
TransUnion, and Equifax appearing correctly.

**Known limitations (observed on real data, not theoretical):**
- **ALL-CAPS false positives — FIXED 2026-09-25.** spaCy mis-tagged
  ALL-CAPS emphasis words (e.g. "OMBUDSMAN", "URGENT", "FRAUD") as `ORG`,
  since it treats all-caps tokens as acronym-like. Confirmed on real CFPB
  data (row 173176).
  `_is_emphasis_false_positive()` in `server/nlp/ner/ner_model.py` now filters
  these: an ALL-CAPS entity whose every alphabetic word has a WordNet
  dictionary entry is treated as emphasis and dropped. Real company names
  (EQUIFAX, TRANSUNION, CFPB, NAVIENT) are not dictionary words, so they
  survive untouched. Company and agency names that *are* also dictionary
  words (CHASE, ALLY, DISCOVER, WELLS FARGO, IRS) are protected by an
  explicit `KNOWN_ORG_TOKENS` whitelist.
  The filter only ever applies to fully-uppercase text — normally-cased
  entities like "Wells Fargo" are never examined. Covered by tests in
  `tests/test_nlp_pipeline.py`.
  **Multi-word company names — FIXED 2026-09-27.** The dictionary-word rule
  above has a real gap: many genuine debt-collector names are built entirely
  from ordinary English words, so "every word is in the dictionary" is true
  of both shouted emphasis AND real company names, and cannot tell them
  apart on its own. Confirmed by direct testing: "PORTFOLIO RECOVERY
  ASSOCIATES", "MIDLAND FUNDING", "CAVALRY PORTFOLIO SERVICES" and
  "CONVERGENT OUTSOURCING" were all being dropped as if they were emphasis
  text, despite being real organisations that appear in CFPB complaints.
  Fixed with `ORG_SUFFIX_WORDS`: an ALL-CAPS entity ending in a known
  organisational-suffix word (ASSOCIATES, RECOVERY, FUNDING, SERVICES,
  MANAGEMENT, GROUP, SYSTEM, OUTSOURCING, and others - see
  `server/nlp/ner/ner_model.py`) is kept regardless of the dictionary check, because
  a shouted phrase essentially never ends this way ("PLEASE HELP ME", "READ
  THIS CAREFULLY" do not end in a corporate noun). Verified against 8 real
  multi-word organisation names (now all kept), 6 multi-word emphasis phrases
  plus the full existing emphasis test set (all still correctly dropped —
  none end in an org-suffix word), and the earlier acronym regression tests
  (still passing). Tests in `tests/test_nlp_pipeline.py`.
  Note this filter runs at **inference** time. The `mentioned_orgs` column
  in `datasets/processed/Consumer_Complaints_nlp_final.csv` was generated
  before the fix and still contains the old false positives. Corrected
  columns are now available as a sidecar — see
  "Regenerated organisation columns" below.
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

### Regenerated organisation columns — `server/nlp/run_ner_refresh.py`
The batch script that built the handoff dataset reads `doc.ents` directly and
so never applied the emphasis filter, which is why its `has_org_mention`,
`org_count` and `mentioned_orgs` columns are stale. `run_ner_refresh.py`
recomputes all three with the filter applied, reusing
`_is_emphasis_false_positive` and `RELEVANT_LABELS` — the same code the live
prediction path uses — so the decision logic is not duplicated. Only the
batching differs: `extract_entities()` calls spaCy once per string, far too
slow for 199,950 rows, so this uses `server.nlp.pipe` with the tagger, parser,
lemmatizer and attribute ruler excluded (NER needs none of them).

**How stale the column was, measured on the full 199,950-row dataset:**
2.0% of rows (3,965 mentions) had an organisation the corrected filter
actually removes as emphasis. A further 31.4% of rows changed only because
the new column also de-duplicates repeated mentions of the same
organisation — the original column never did that, so that share was never
a filter-correctness issue. 66.6% of rows are identical. An earlier estimate
of "39% of rows changed" on a 2,000-row sample conflated these two effects
and overstated the filter's real reach; corrected here once the full-dataset
breakdown was available.

Output goes to a **sidecar**, `datasets/processed/ner_orgs_corrected.csv`,
keyed on `Complaint ID`, rather than editing the handoff file in place.
`CLAUDE.md` states `datasets/` is the source of truth and is never edited, the
file is 1.9GB, and no model consumes these columns (training reads
`processed_text`), so rewriting it would risk the project's central artifact
for no modelling gain. `--write-full-copy` produces a merged copy at a new
path for anyone who wants one; the original is never touched.

Performance notes, measured rather than assumed: spaCy NER is 92% of the
runtime (126.7s of 137s per 2,000 rows), CSV reading is 0.2s. spaCy's own
`n_process` was tried and abandoned — on this Windows setup under `python -m`
it never spawned a worker and the run simply blocked. Parallelism is instead
plain OS processes over disjoint `--start/--end` row ranges, verified to align
exactly with source rows and not overlap.

## Open Items / TODO
- Non-entity phrase false positives and dash-crossing spans (above) remain
  unmitigated — they are spaCy model behaviour, and both are rare enough
  that a targeted fix risks removing real entities.
- ~~`mentioned_orgs` in the handoff CSV predates the ALL-CAPS fix.~~
  **Done** — corrected columns regenerated into a sidecar (above). The handoff
  CSV's own columns are deliberately left as they were; anything consuming
  them should join the sidecar on `Complaint ID`.

## Changelog
- 2026-09-27 — Fixed the emphasis filter dropping real multi-word company
  names made entirely of dictionary words (e.g. "Portfolio Recovery
  Associates"). See Results/Metrics above and docs/system_audit_report_2.md.
- 2026-09-25 — ALL-CAPS emphasis false positives fixed via a WordNet
  dictionary-word check plus a known-org whitelist
  (`_is_emphasis_false_positive`). Verified: "URGENT"/"FRAUD" dropped,
  "Wells Fargo"/"EQUIFAX"/"CFPB"/"IRS" kept. Regression tests added in
  `tests/test_nlp_pipeline.py`.
- 2026-09-11 — Ran across the full 199,950-row dataset via
  `server/nlp/run_full_nlp_pipeline.py`; 71.4% of rows had at least one ORG.
- 2026-09-06 — NER verified against real CFPB data; limitations documented.
- 2026-09-05 — scaffold created