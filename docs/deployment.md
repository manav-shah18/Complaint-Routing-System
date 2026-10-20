# Deployment

## Status
Complete (local product). Not hardened for public/production hosting — see Open Items.

## Objective
Package the final model and NLP pipeline for inference, and integrate it with the backend API, a database, and a user interface.

## Inputs
Trained checkpoints (`server/nlp/saved_models/*_best.pt`), the serving configuration
(`production_model.json`), the vocabulary (`vocab.json`), and the shared
preprocessing pipeline.

## Outputs
A locally runnable product: `python -m uvicorn server.backend.main:app` serves both
the JSON API and the web UI, backed by MongoDB (migrated from SQLite
2026-09-27 — see the Database section and Changelog below).

## Implementation Summary

### Prediction service — `server/nlp/prediction/service.py`
The single place where NLP, the models, and routing are wired together.
- `ComplaintRoutingService.__init__` loads checkpoints, vocabulary and
  spaCy/NLTK resources **once**; `get_service()` is a process-wide singleton
  so the API never reloads per request.
- **One model serves both heads**: `gru_multitask_rmsprop_big_noweights_seed7`,
  named in `production_model.json` (why: `docs/evaluation.md`). Composite
  serving (a different run per head, sharing one input tensor) is still
  supported: `_resolve_runs()` reads the composite or single-model form of
  `production_model.json`, and falls back through
  `gru_multitask → lstm_multitask → gru → lstm → ffnn` if that file is absent,
  so the service still works on a partially-trained project.
- **Urgency High offset** (since 2026-10-20). `urgency_adjustment.json` adds
  +2.5 to the High logit, chosen against human labels to stop the model
  under-calling High (`docs/evaluation.md`). Applied only when its `run_name`
  matches the served urgency model, and only to readable text (enough words,
  mostly recognised) — on gibberish it manufactured High urgency, and the
  review queue sorts by urgency. Department output is never touched.
  Reported in `model_info.urgency_offsets`.
- **Serving artifacts are in git** (since 2026-10-21) so a clone runs
  without hand-copying files: the served checkpoint, `vocab.json`,
  `production_model.json`, `calibration.json` and `urgency_adjustment.json`
  are whitelisted in `.gitignore`. Every other checkpoint, log and training
  output stays local. Switching the served model means whitelisting the new
  checkpoint (~19 MB) — commit only what is served, since binaries stay in
  history forever.
- `predict(text)` runs `NLPPipeline` → gibberish stripping → model(s) →
  softmax → quality gate → `route_complaint()`, returning one
  JSON-serializable dict with the routing decision, every NLP step's output
  (for the UI's NLP panel), attention-based explanation (for the DL panel),
  input-quality signals, and which models produced it.
- Guarantees the live path uses the **same** preprocessing as training,
  because it calls the same `NLPPipeline` rather than reimplementing cleaning.

### Junk-input handling — `server/nlp/prediction/sanitize.py`, `quality.py`
Keyboard-mash words are stripped before the model sees them (real names
protected via vocabulary, capitalization and NER), and anything still
doubtful is routed to "Human Review" rather than a department. Thresholds
were measured on the held-out test split. Full rationale in
`docs/routing_logic.md`.

### Backend API — `server/backend/main.py`, `server/backend/schemas/complaint.py`
- `GET /health` — liveness, which models are loaded (both heads), stored
  complaint count.
- `POST /predict` — classify and route **without** saving.
- `POST /complaints` — classify, route, and save. Returns `complaint_id`.
- `GET /complaints` — history with paging, free-text `search`, and filters
  for `status`, `department` and `urgency`. `sort=priority` returns
  work-queue order (High urgency first, oldest-first within a level so
  nothing starves); `sort=recent` (default) and `oldest` are also accepted.
- `GET /complaints/{id}` — one saved complaint with its full decision.
- `GET /queue/summary` — counts per routing status and per urgency.
- `PATCH /complaints/{id}/status` — move a complaint through the queue
  (`queued`, `needs_review`, `in_progress`, `resolved`, `rejected`).
- Pydantic schemas validate input (non-empty, 10–20,000 chars) and produce
  clear `422` messages; unknown ids give `404`; a missing model gives `503`
  with the exact training command to run.
- Contains **no model logic** — it calls the prediction service and the
  database layer only, per the CLAUDE.md layering rule.
- Model loading happens in a FastAPI `lifespan` handler, and a failure there
  is caught: the server still starts and reports the problem through
  `/health` rather than refusing to boot.

### Database — `server/database/db.py` (MongoDB, migrated from SQLite 2026-09-27)
- One collection (`complaints`, in a `complaint_routing` database by
  default), accessed via `pymongo`. No ORM, matching the original
  "zero infrastructure beyond the store itself" intent — MongoDB Community
  Server is the one extra thing to install and run (README.md Setup).
- Stores exactly the same fields as before (complaint text, department +
  confidence + full probability map, the model's `suggested_department` when
  routed to Human Review, urgency + confidence + source, entities, order IDs,
  extracted information, explanation, review reasons, input-quality signals,
  routing status, which model ran, a UTC timestamp), plus an internal
  `urgency_rank` field used for queue ordering.
- **List/dict fields are stored as native BSON**, not JSON-encoded strings —
  the main simplification this migration brought. SQLite has no JSON column
  type, so every nested structure (probabilities, entities, extracted info)
  had to be `json.dumps`'d on write and `json.loads`'d on every read; Mongo
  stores and returns them as real dicts/lists directly, and this is also what
  lets MongoDB Compass render them as an inspectable document tree rather
  than an opaque string.
- Filtering and search use a Mongo query filter (`_build_filter`) instead of
  a SQL WHERE clause; search text is escaped with `re.escape()` before being
  used in a `$regex` match, so a search string cannot be interpreted as regex
  syntax — the direct Mongo equivalent of parameterised `LIKE`, verified with
  the same "search for SQL injection syntax, confirm zero results and an
  intact collection" test that existed before. Listing and counting still
  share one filter builder so they can never disagree.
- `sort=priority` (High urgency first, oldest-first within a level) is a
  plain field sort on the stored `urgency_rank`, not an aggregation pipeline
  — simpler than the SQL `CASE WHEN` it replaced, same ordering guarantee.
- The database name resolves at **call** time (`_resolve`), not import time —
  same discipline the SQLite version already had, carried over rather than
  reintroducing that class of bug. `COMPLAINTS_DB_PATH` still overrides it
  (now naming a Mongo database instead of a file); `COMPLAINTS_MONGO_URI`
  overrides which server to connect to.
- **Sequential integer ids**, not MongoDB's native ObjectId, so the API
  contract (`GET /complaints/{id}: int`, all existing tests, the frontend's
  "saved as #57") needed zero changes. Implemented with the standard MongoDB
  atomic-counter pattern (`find_one_and_update` with `$inc` on a `counters`
  collection) — verified this stays collision-free under real concurrent
  writes (see docs/system_audit_report.md's concurrency testing).
- **No schema migrations.** MongoDB documents are schemaless, so a field
  added later simply does not exist on older documents; every read already
  uses `.get(field, default)`. This retires the SQLite-era `ADDED_COLUMNS`
  list and the one-time table rebuild `_relax_department_confidence()` had to
  do to relax a `NOT NULL` constraint SQLite could not `ALTER TABLE` around —
  that whole class of problem does not exist here.
- **Connection lifecycle**: one `MongoClient` for the process's lifetime,
  created lazily and reused (pymongo pools connections internally - this is
  the correct usage pattern, not a missed close). Explicitly closed in
  `server/backend/main.py`'s lifespan shutdown via `db.close_client()`. The SQLite
  version opened and implicitly-never-closed a new connection per call,
  relying on CPython's garbage collection (verified not to leak in practice,
  but not the textbook-correct pattern) — this migration was the natural
  point to fix that rather than patch code being replaced.
- **Existing complaint history was not discarded.** A one-time script
  (`python -m server.database.migrate_sqlite_to_mongo`) copies every row from the
  old `server/database/complaints.db` into MongoDB, preserving ids and advancing the
  new auto-increment counter past the highest migrated id. Run once against
  the real 56-row database; all 56 rows verified present afterward.
- Contains no NLP or model logic.

### Frontend — `client/`
Plain HTML/CSS/JS (no build step, no framework), served by the same FastAPI
process so the demo needs one command.
- Complaint box with one-click example complaints.
- **Routing decision** strip: department (or "Human Review" with the model's
  suggestion), urgency (colour-coded), queue status, and an amber banner
  listing why a complaint was held back.
- **Review queue**: the complaints the model would not route on its own,
  most urgent first, each showing the model's suggestion, why it was held,
  and Start / Resolve / Reject buttons. This is what closes the loop — before
  it, complaints were flagged and then nothing could act on them.
- **Search and filters** on the history table (free text, status, urgency,
  department, sort order). Filtering re-queries the server rather than
  filtering in the browser, so totals and paging stay correct.
- **NLP output panel**: cleaned text, processed text, POS tags, named
  entities, extracted money/dates/order IDs/urgency keywords, linguistic
  features.
- **DL output panel**: department probability bars, urgency probability bars,
  and the words the attention layer weighted most heavily.
- **History table** of saved complaints.
- Loading and error states; talks only to the backend API.
- **Visual refresh by Vishakha (2026-10-13, branch `vishakha`), adopted
  2026-10-20**: new header/navigation, responsive layout, section anchors,
  ARIA live regions, and one `apiRequest()` helper that turns every non-2xx
  response into a readable error. Only the three `client/` files were taken
  from that branch; it works against the existing API unchanged (it reads
  `/health`'s `model_load_error` if present and falls back if not). The
  branch's `requirements.txt` edit (duplicate pins, conflicting `pandas`)
  and a stale top-level `nlp/` folder from an old `uat` merge were
  deliberately not taken.

### Operations
- Run: `python run.py` → http://127.0.0.1:8000. A launcher at the project
  root (since 2026-10-21): pings MongoDB and, if it's local and down, starts
  `mongod` on `server/database/mongo_data/` (stopping it on exit); moves to
  the next free port if 8000 is taken; then calls `uvicorn.run()` with
  reload watching only `server/` and `client/`. Manual equivalent:
  `python -m uvicorn server.backend.main:app --reload`.
  Use `python -m uvicorn`, not bare `uvicorn`: on Windows pip installs
  console scripts into a user `Scripts\` folder that is often not on PATH.
- `python -m server.nlp.training.status` — reports whether a training process is
  alive (via OS/GPU process inspection) and which runs have completed, from
  checkpoints and logs. Works across sessions because it reads the
  filesystem, not in-process state. `--watch` refreshes until done.

## Key Decisions & Rationale
- **Frontend served by the backend.** One command runs the whole product.
  Avoids CORS setup and a second dev server for a demo whose point is showing
  the pipeline working.
- **SQLite over Postgres, originally** (2026-09-25) — the project needed to
  run locally with no extra infrastructure, and complaint history was small
  and single-writer.
- **MongoDB over SQLite, since 2026-09-27** — requested specifically so
  complaint history can be watched live in MongoDB Compass while the product
  runs, and because storing predictions' nested structures (probabilities,
  entities, extracted info) as native documents removed the JSON-string
  encode/decode SQLite's TEXT columns required. Costs one extra thing to
  install and run (`mongod`) that SQLite didn't need — accepted as worthwhile
  for a demo whose whole point is showing the system's work, including its
  stored data, transparently.
- **Models loaded once at startup, not per request.** Loading two sequence
  models plus spaCy takes seconds; per-request would make the UI unusable.
- **The API never hides where an answer came from.** `urgency_source`,
  `model_info` (both heads), `review_reasons` and `input_quality` are always
  returned, because the urgency labels are heuristic and the confidence is
  uncalibrated — overstating either would be misleading.
- **Prediction service is separate from the API.** Any other caller (a batch
  job, a CLI, a different web framework) can import it directly.

## Results / Metrics
Verified end to end on 2026-09-25:
- `pytest tests/` — **129 unit/integration tests passing**, covering
  preprocessing, POS tagging, NER filtering, information extraction,
  taxonomy, routing, the gibberish sanitizer, the input-quality gate, the
  prediction service, every API endpoint, and the database layer (including
  the migration, filters, search, priority ordering and status transitions).
- `pytest tests/test_frontend_e2e.py` — browser tests that drive a real
  Chromium against a real uvicorn process on a throwaway database. They cover
  the full loop: routing a genuine complaint, the NLP and DL panels, POS tags
  not collapsing to all-NOUN, junk input landing in Human Review, the warning
  clearing again, search filtering, and resolving an item from the review
  queue. They skip themselves if Playwright, Chromium or a trained checkpoint
  is missing, so a fresh clone still passes.
  The fixture sends the server's output to a **file, never a pipe**. With
  `stdout=subprocess.PIPE` and nothing draining it, uvicorn's per-request
  access log filled the ~64KB OS pipe buffer after about eight submissions and
  the server blocked permanently on `write()`; the request never returned, the
  submit button stayed disabled, and the remaining tests failed on `click`
  rather than on any assertion. The symptom looked like a product bug and was
  not one — the same 4-minute hang reproduced with the GPU completely idle,
  while the identical request sequence driven against a file-logging server
  passed every time. Runtime went from 363s (blocked) to 42s once fixed.
- `POST /complaints` → database round trip confirmed for both a
  normally-routed complaint and a Human Review one (null department
  confidence) — originally against SQLite, re-verified against MongoDB after
  the 2026-09-27 migration, plus the full test suite (226 tests) and the
  browser end-to-end suite (12 tests), all passing against a real local
  MongoDB server.

## Open Items / TODO
- **Not production-hardened**: CORS is fully open, there is no authentication
  or rate limiting, and the local MongoDB server has no access control.
  Fine locally; none acceptable on the public internet.
- No Dockerfile or deployment manifest.
- The review queue has no per-reviewer assignment or audit trail — a status
  change records the new state but not who made it or when.
- Resolved complaints are never re-fed into training, so reviewer decisions
  do not improve the model.
- The server must be restarted to pick up a newly selected production model.

## Changelog
- 2026-10-21 — Added `run.py`, a one-command launcher (auto-starts
  MongoDB, picks a free port).
- 2026-10-21 — The five serving artifacts are now committed (whitelisted in
  `.gitignore`), so teammates no longer need the model files sent
  separately. Urgency offset restricted to readable text after live testing
  showed gibberish being pushed to High.
- 2026-10-20 — Adopted Vishakha's UI refresh (client files only). Service
  applies the human-label urgency offset (`urgency_adjustment.json`).
- 2026-09-27 — Full-system audit and hardening pass. Fixed a server crash on
  out-of-range complaint IDs, a confidence-gate cache bug, an ASCII-only input
  check that falsely rejected non-English complaints, and model selection
  reading a model's urgency score from the wrong training epoch (see
  docs/system_audit_report.md for the full writeup — that report also records
  one finding deliberately left as an open decision rather than acted on).
  Persistence migrated from SQLite to MongoDB: existing history preserved via
  a one-time migration script, connection lifecycle now explicit (one shared
  client, closed at shutdown, rather than SQLite's per-call connections left
  for garbage collection), and complaint history can now be watched live in
  MongoDB Compass. Also fixed a real debt-collector name filtering bug in
  `server/nlp/ner/ner_model.py` (multi-word company names made entirely of ordinary
  dictionary words, e.g. "Portfolio Recovery Associates", were being filtered
  out as if they were shouted emphasis text) and tidied up two complaint-length
  limits that disagreed with each other without documenting why. 226 unit
  tests and 12 browser tests passing throughout. See docs/system_audit_report.md
  and docs/system_audit_report_2.md.
- 2026-09-26 — Fixed a deadlock in the browser-test fixture: the uvicorn
  subprocess logged to an unread pipe, so it blocked forever once the buffer
  filled and 4 of 12 E2E tests failed on timeouts. Server output now goes to a
  file whose path is named in the skip messages. Suite back to 12/12 in 42s.
- 2026-09-25 — Review queue added (priority ordering, status transitions,
  queue summary), plus history search and filtering, and checked-in Playwright
  browser tests. Database path now resolves at call time, fixing test
  isolation.
- 2026-09-25 — Composite (per-head) model serving, gibberish sanitizer,
  input-quality gate with Human Review routing, database migrations, and the
  `server.nlp.training.status` operations tool documented. Test count 110.
- 2026-09-25 — Prediction service, FastAPI backend, SQLite persistence and
  web UI implemented and verified end to end; phase moved from Not Started
  to Complete.
- 2026-09-05 — scaffold created
