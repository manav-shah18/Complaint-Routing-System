# Deployment

## Status
Complete (local product). Not hardened for public/production hosting — see Open Items.

## Objective
Package the final model and NLP pipeline for inference, and integrate it with the backend API, a database, and a user interface.

## Inputs
Trained checkpoints (`nlp/saved_models/*_best.pt`), the serving configuration
(`production_model.json`), the vocabulary (`vocab.json`), and the shared
preprocessing pipeline.

## Outputs
A locally runnable product: `python -m uvicorn backend.main:app` serves both
the JSON API and the web UI, backed by SQLite.

## Implementation Summary

### Prediction service — `nlp/prediction/service.py`
The single place where NLP, the models, and routing are wired together.
- `ComplaintRoutingService.__init__` loads checkpoints, vocabulary and
  spaCy/NLTK resources **once**; `get_service()` is a process-wide singleton
  so the API never reloads per request.
- **Composite serving.** The department and urgency heads peak on different
  architectures, so the service loads the best model for each and runs both
  (department from `lstm_multitask`, urgency from `gru_multitask` — see
  `docs/evaluation.md`). Both are sequence models over the same vocabulary,
  so one input tensor is built and shared; the composite costs one extra
  forward pass. `_resolve_runs()` reads the composite or single-model form of
  `production_model.json`, and falls back through
  `gru_multitask → lstm_multitask → gru → lstm → ffnn` if that file is absent,
  so the service still works on a partially-trained project.
- `predict(text)` runs `NLPPipeline` → gibberish stripping → model(s) →
  softmax → quality gate → `route_complaint()`, returning one
  JSON-serializable dict with the routing decision, every NLP step's output
  (for the UI's NLP panel), attention-based explanation (for the DL panel),
  input-quality signals, and which models produced it.
- Guarantees the live path uses the **same** preprocessing as training,
  because it calls the same `NLPPipeline` rather than reimplementing cleaning.

### Junk-input handling — `nlp/prediction/sanitize.py`, `quality.py`
Keyboard-mash words are stripped before the model sees them (real names
protected via vocabulary, capitalization and NER), and anything still
doubtful is routed to "Human Review" rather than a department. Thresholds
were measured on the held-out test split. Full rationale in
`docs/routing_logic.md`.

### Backend API — `backend/main.py`, `backend/schemas/complaint.py`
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

### Database — `database/db.py`
- Plain `sqlite3`, no ORM — one table, zero infrastructure to install.
- Stores complaint text, department + confidence + full probability map,
  the model's `suggested_department` when routed to Human Review, urgency +
  confidence + source, entities, order IDs, extracted information,
  explanation, review reasons, input-quality signals, routing status, which
  model ran, and a UTC timestamp.
- List/dict fields are stored as JSON strings and decoded on read.
- Filtering, search and ordering happen in SQL (`_build_filters`,
  `SORT_ORDERS`), with the search term parameterised — never interpolated —
  so a complaint containing SQL cannot affect the query. Listing and counting
  share one filter builder so they can never disagree.
- The database path resolves at **call** time (`_resolve`), not import time.
  A module-level default argument is bound once when the function is defined,
  which silently made tests write to the real database instead of their
  temporary one. `COMPLAINTS_DB_PATH` also overrides it.
- **Migrations.** `init_db()` adds columns introduced after the first
  release, and rebuilds the table (create/copy/swap) when it detects the old
  `department_confidence NOT NULL` shape, which SQLite cannot relax with
  `ALTER TABLE`. Existing complaint history is preserved — verified against a
  copy of a real 21-row database.
- Contains no NLP or model logic.

### Frontend — `frontend/src/`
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

### Operations
- Run: `python -m uvicorn backend.main:app --reload` → http://127.0.0.1:8000
  Use `python -m uvicorn`, not bare `uvicorn`: on Windows pip installs
  console scripts into a user `Scripts\` folder that is often not on PATH.
- `python -m nlp.training.status` — reports whether a training process is
  alive (via OS/GPU process inspection) and which runs have completed, from
  checkpoints and logs. Works across sessions because it reads the
  filesystem, not in-process state. `--watch` refreshes until done.

## Key Decisions & Rationale
- **Frontend served by the backend.** One command runs the whole product.
  Avoids CORS setup and a second dev server for a demo whose point is showing
  the pipeline working.
- **SQLite over Postgres.** The project must run locally with no extra
  infrastructure, and complaint history is small and single-writer.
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
- `POST /complaints` → SQLite round trip confirmed for both a normally-routed
  complaint and a Human Review one (NULL department confidence).

## Open Items / TODO
- **Not production-hardened**: CORS is fully open, there is no authentication
  or rate limiting, and SQLite is a single file. Fine locally; none
  acceptable on the public internet.
- No Dockerfile or deployment manifest.
- The review queue has no per-reviewer assignment or audit trail — a status
  change records the new state but not who made it or when.
- Resolved complaints are never re-fed into training, so reviewer decisions
  do not improve the model.
- The server must be restarted to pick up a newly selected production model.

## Changelog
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
  `nlp.training.status` operations tool documented. Test count 110.
- 2026-09-25 — Prediction service, FastAPI backend, SQLite persistence and
  web UI implemented and verified end to end; phase moved from Not Started
  to Complete.
- 2026-09-05 — scaffold created
