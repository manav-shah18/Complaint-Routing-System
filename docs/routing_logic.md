# Routing Logic

## Status
Complete

## Objective
Map the model predictions (category and urgency) to specific departments and prioritize the queue.

## Inputs
- `department_probs`: list of 8 floats (softmax over `taxonomy.DEPARTMENTS`).
- `urgency_probs`: list of 3 floats, or `None` when the serving model has
  no urgency head.
- `fallback_urgency`: a `taxonomy.URGENCY_LEVELS` value, required when
  `urgency_probs` is `None`.

## Outputs
A JSON-serializable dict: `department`, `department_confidence`,
`department_probabilities`, `urgency`, `urgency_confidence`,
`urgency_probabilities`, `source`.

## Implementation Summary
- `server/nlp/routing_logic/router.py` — `route_complaint()`, a **pure function**.
  Argmax over the probability vectors, then names looked up through
  `server/nlp/labels/taxonomy.py`.
- Deliberately takes plain Python floats/lists, not torch tensors, and
  imports no torch. This keeps the routing layer importable by `server/backend/`
  and by tests without loading a deep-learning framework.
- Department → department name mapping lives in
  `server/nlp/labels/taxonomy.py`, shared with training and evaluation, so the
  label indices the model was trained on and the names shown in the UI can
  never drift apart.
- `server/nlp/prediction/service.py` is the caller: it softmaxes the model logits,
  computes the heuristic fallback urgency when needed, calls
  `route_complaint()`, and attaches the result to the API response.

### Input-quality gate — `server/nlp/prediction/quality.py`
A softmax always sums to 1, so the model returns *some* department with
*some* confidence no matter what it is given. Found by manual testing:
`"afhsvbuccnaoicnqd i need money"` was routed to "Money Transfers & Digital
Services" at **89.7% confidence** (it had latched onto "money"), and
`"customer harrasment"` (two words) to a department at 37.8%.

`assess_input_quality()` now checks three signals and returns
`routing_status = "needs_review"` with human-readable reasons instead of a
falsely confident department:

| Signal | Threshold | Why this value |
|---|---|---|
| Usable tokens after cleaning | `< 4` | Only **0.20%** of real test complaints are shorter |
| Out-of-vocabulary word ratio | `>= 0.25` | Only **0.04%** of real test complaints reach this |
| Model confidence | **measured per model** | See below - currently `< 0.56` |

The first two thresholds were measured on the 19,995-complaint held-out test
split, not guessed, so the gate almost never fires on a genuine complaint.

#### The confidence threshold is a property of the served model
It used to be the constant `0.50`, measured once against `lstm_multitask`.
That was wrong in a way that only showed up when the served model changed: a
different model has a differently shaped softmax and its own calibration
temperature, so the same number stops meaning the same thing. Swapping in
`gru_rmsprop` raised the share of **short** complaints held for review from
9.0% to 15.6% at identical accuracy, purely from the frozen constant.

`server/nlp/evaluation/calibrate.py` now derives the cut-off for whichever model it
calibrates and stores it in `server/nlp/saved_models/calibration.json`;
`quality.py`'s `load_gate_settings()` reads it **at call time** (not bound at
import - the same mistake that once made the database tests write to the real
database) and falls back to `DEFAULT_MIN_CONFIDENCE = 0.50` when no
calibration exists, so a fresh clone still runs. The cache is keyed on the
file's mtime, so a recalibration takes effect without a restart.

For the model serving today that yields `min_confidence = 0.56`: 9.86% of
genuine complaints held back, those held back 47.3% accurate, those passed
90.0% accurate. The derivation and both of its knobs are documented in
`docs/evaluation.md`.

The reason text shown to a reviewer quotes the *measured* accuracy of the
held-back band rather than a hard-coded phrase, so it cannot drift away from
the number it describes.

### Gibberish removal — `server/nlp/prediction/sanitize.py`
Rather than only *flagging* unreadable input, keyboard-mash words are now
stripped before the model sees them, so the rest of a real complaint still
gets classified. A token is dropped only if it fails **all four**
protections: it is not in the trained vocabulary, not in WordNet, not
capitalized in the original text, and not part of a detected named entity.

Why those four, and specifically why **not** POS tagging alone (the obvious
first idea — "keep it if it's tagged a noun, since names aren't in
dictionaries"): tested directly and it does not hold up. NLTK defaults
unknown words to `NN`, so `afhsvbuccnaoicnqd/NN` is indistinguishable from a
real noun; on the lowercased text the pipeline produces, every name
collapses to `NN`/`JJ`; and even on case-preserved text the real companies
`Navient/JJ` and `Experian/JJ` were tagged adjectives. Vocabulary membership
plus capitalization proved far more reliable — measured, every real company
name tested (navient, experian, transunion, ocwen, nelnet, sallie, mae,
equifax, citibank, barclays) is in the trained vocabulary, while every
gibberish string is in neither the vocabulary nor WordNet. Capitalization
covers the remaining gap: "Truist" is in neither, but is always written
capitalized.

If every token looks like gibberish, nothing is stripped — the model is
never handed an empty sequence, and the quality gate flags it instead.

This does **not** breach the "preprocessing identical at train and inference"
rule: the 200K training complaints contain no keyboard mash, so removing it
from live input makes that input look *more* like training data, not less.
It runs after the shared preprocessing pipeline, as a guard on untrusted
user text.

### "Human Review" as a routing destination
A complaint that fails the quality gate is routed to
`taxonomy.HUMAN_REVIEW_DEPARTMENT` ("Human Review") instead of being sent to
a department it probably doesn't belong to. The model's own pick is kept and
clearly labelled as `suggested_department` so a reviewer can see what it
thought, and all eight probabilities are still returned.

**Human Review is deliberately NOT in `taxonomy.DEPARTMENTS`.** It is applied
by the router after the model runs. Adding it to that list would change the
model's output layer from 8 classes to 9 and invalidate every trained
checkpoint.

Measured confidence-vs-accuracy on the test split (GRU), which is what
makes the confidence threshold meaningful:

| Confidence band | Share of complaints | Accuracy |
|---|---|---|
| < 0.5 | 4.1% | 0.35 |
| 0.5 – 0.7 | 9.4% | 0.55 |
| 0.7 – 0.9 | 15.4% | 0.71 |
| > 0.9 | 71.5% | **0.94** |

The API returns `review_reasons` and `input_quality` alongside the
prediction, both are stored in SQLite, and the UI shows an amber
"Needs human review — not routed automatically" banner listing the reasons.

## Key Decisions & Rationale
- **The 8-department taxonomy** and its rationale are recorded in
  `docs/shared_decisions.md` (18 raw CFPB `Product` values collapse to 8
  real departments because CFPB changed its survey wording across years).
- **Urgency always has a value, and always says where it came from.**
  If the serving model has an urgency head, `source` is `"model"`. If not,
  urgency comes from the documented keyword rule
  (`taxonomy.compute_urgency_label`) and `source` is
  `"heuristic_fallback"`. The API and UI both show this, so a user is
  never misled into thinking a rule-based guess was a model prediction.
- **The fallback reuses `taxonomy.compute_urgency_label`** rather than
  reimplementing the rule, so live predictions and training labels come
  from exactly one definition.
- **Queue status is `"queued"` or `"needs_review"`.** Confident,
  well-formed complaints are queued to their department; anything failing
  the input-quality gate above is held for a human instead.
  `server.database.db.update_routing_status()` exists to move a complaint on
  (e.g. to `"in_progress"` / `"resolved"`) once a real queue is built.
- **The gate reports *why*, not just that it refused.** A bare "low
  confidence" tells an operator nothing; "25% of the words were not
  recognised (e.g. afhsvbuccnaoicnqd)" tells them it is junk input, while
  "only 2 usable words" tells them to ask the customer for detail.
- **A confident model cannot override unrecognisable input.** The gibberish
  case scored 89.7%, so confidence alone would have let it through — the
  OOV check is what catches it.

## Results / Metrics
Spot-checked against real complaint text through the running API:

| Complaint (abridged) | Department | Confidence | Urgency |
|---|---|---|---|
| "Wells Fargo keeps calling me about a debt I already paid off…" | Debt Collection | 68.4% | Low |
| "Someone opened a credit card in my name… identity theft and fraud" | Card Services | 56.3% | High |
| "Incorrect information on my credit report… never completed their investigation" | Credit Reporting & Disputes | 53.3% | High |
| "Navient keeps calling me about a student loan I already paid off…" | Student Loans | 99.0% | Low |

Low-quality input, after gibberish stripping and review routing:

| Input | Routed to | Model's suggestion | Why held |
|---|---|---|---|
| "afhsvbuccnaoicnqd i need money" | **Human Review** | Money Transfers (93.9%) | 1 unreadable word removed; only 3 usable words left |
| "customer harrasment" | **Human Review** | Banking Operations (30.1%) | only 2 usable words; confidence 30% |
| "asdkjh qwe zxc" | **Human Review** | Money Transfers (74.9%) | 100% of words unrecognised |

Output confirmed JSON-serializable and stored/retrieved intact through
SQLite. Covered by `tests/test_taxonomy_and_routing.py`.

## Open Items / TODO
- ~~Softmax confidence is not calibrated~~ **Done.** Temperature scaling
  (T = 1.2982, fitted on validation) is applied at inference, cutting
  expected calibration error from 0.0454 to 0.0104 without changing a single
  prediction. A reported 0.85 now corresponds to ~85% accuracy, so the
  confidence threshold is principled rather than empirical. See
  `docs/evaluation.md`.
- **The quality gate is not a spam/abuse filter.** It catches junk and
  ambiguity, not deliberately adversarial input written to look like a
  real complaint.
- ~~No priority queue~~ **Done.** `sort=priority` orders High urgency first
  and oldest-first within each level, so nothing starves. Automatic
  escalation of `High` items (paging someone) is still not implemented.
- ~~Nothing consumes the `needs_review` queue~~ **Done.** The UI has a review
  queue ordered by urgency with Start / Resolve / Reject actions, backed by
  `PATCH /complaints/{id}/status` and `GET /queue/summary`.

## Changelog
- 2026-09-25 — Gibberish stripping (`server/nlp/prediction/sanitize.py`) added, with
  proper-name protection via vocabulary, capitalization and NER. POS-tag-based
  protection was tested first and rejected as unreliable (see above).
  Complaints failing the quality gate now route to a "Human Review"
  destination carrying the model's guess as `suggested_department`, rather
  than to a department. 15 further tests in
  `tests/test_sanitize_and_review_routing.py`.
- 2026-09-25 — Input-quality gate (`server/nlp/prediction/quality.py`) added after
  manual testing showed gibberish routed at 89.7% confidence. Thresholds
  derived from the held-out test split; surfaced through the API, SQLite and
  the UI; 14 regression tests in `tests/test_input_quality.py`.
- 2026-09-25 — `route_complaint()` implemented, wired into the live
  prediction service and API, and verified end to end through the UI.
- 2026-09-05 — scaffold created
