# CLAUDE.md — Customer Complaint Routing System

## Project Scope
A NLP and Deep Learning pipeline that classifies customer complaints by category and urgency, then routes them to the appropriate department.

## NLP Topics Covered (checklist — update status as work lands)
- [x] Text Preprocessing & Tokenization — docs/preprocessing.md
- [x] POS Tagging — docs/pos_tagging.md
- [x] NER — docs/ner.md
- [x] Information Extraction — docs/information_extraction.md
- [x] Semantic Analysis — docs/semantic_analysis.md
- [x] Text Classification — docs/model_architecture.md

## Deep Learning Topics Covered (checklist)
- [x] Feedforward Neural Networks — docs/model_architecture.md
- [x] LSTM — docs/model_architecture.md
- [x] GRU — docs/model_architecture.md
- [x] Word Embeddings — docs/word_embeddings.md
- [x] Optimization Algorithms — docs/training_and_optimization.md

## Tech Stack
- Python 3.10+
- NLP: nltk, spacy (en_core_web_md), beautifulsoup4, contractions, emoji
- Data: pandas, numpy
- Deep learning: torch (PyTorch), scikit-learn, matplotlib
- Backend: fastapi, uvicorn, pydantic
- Database: SQLite (stdlib `sqlite3`)
- Frontend: plain HTML/CSS/JS (no build step)
- Tests: pytest, httpx

Exact pins in `requirements.txt`. Two non-pip downloads are also required
(`en_core_web_md` and several NLTK data packs) — see README.md Setup.

## Folder Map
- backend/   — API layer, never predicts, never trains
- nlp/       — all AI logic, one subfolder per topic (see docs/):
  - nlp/preprocessing, pos_tagging, ner, information_extraction, semantic — NLP phases
  - nlp/labels — department + urgency taxonomy (single source of truth)
  - nlp/word_embeddings, feature_engineering — vocabulary and embeddings
  - nlp/model_architecture — FFNN / LSTM / GRU model definitions
  - nlp/training — data prep, training loop, model selection, status
  - nlp/evaluation — test-set metrics and confusion matrices
  - nlp/routing_logic — model output to routing decision (pure functions)
  - nlp/prediction — live prediction service, input-quality gate, sanitizer
- datasets/  — raw/processed/train/test/validation, source of truth, never edited
- frontend/  — UI only, talks only to backend
- database/  — schema + queries (SQLite)
- docs/      — phase-by-phase documentation (this is where the detail lives)
- notebooks/ — experiments only, never imported by backend
- tests/     — automated tests across NLP, model, routing, API, database

### Key entry points
- `nlp/pipeline.py` — `NLPPipeline.process()`, single-complaint NLP
- `nlp/prediction/service.py` — the one place NLP + model + routing meet
- `nlp/training/prepare_data.py` → `train.py` → `select_production_model.py`
- `python -m nlp.training.monitor` — live training progress bar (Ctrl+C to stop watching)
- `python -m nlp.training.status` — one-shot text summary of training state
- `nlp/prediction/quality.py` + `sanitize.py` — junk-input handling
- `nlp/evaluation/evaluate.py` — test-set metrics and confusion matrices
- `backend/main.py` — FastAPI app (also serves the UI)
- Run the product: `python -m uvicorn backend.main:app --reload` → http://127.0.0.1:8000

## Current Status (update this table whenever a phase's status changes — this table IS the docs index)
| Phase | Status | Doc |
|---|---|---|
| Data Collection & EDA | Complete | docs/data_collection_and_eda.md |
| Preprocessing | Complete | docs/preprocessing.md |
| POS Tagging | Complete | docs/pos_tagging.md |
| NER | Complete | docs/ner.md |
| Information Extraction | Complete | docs/information_extraction.md |
| Semantic Analysis | Complete | docs/semantic_analysis.md |
| Word Embeddings | Complete | docs/word_embeddings.md |
| Model Architecture | Complete | docs/model_architecture.md |
| Training & Optimization | Complete | docs/training_and_optimization.md |
| Evaluation | Complete | docs/evaluation.md |
| Routing Logic | Complete | docs/routing_logic.md |
| Deployment | Complete (local product; not production-hardened) | docs/deployment.md |

Cross-cutting decisions that don't belong to one phase live in `docs/shared_decisions.md`.

## Conventions for contributors and AI agents
- Read this file first. Only open the specific docs/*.md file relevant to the task at hand — do not re-read the whole repo for context.
- Never edit files in nlp/saved_models/ by hand — those are training output only.
- Never let backend/ contain model logic, and never let frontend/ call nlp/ or database/ directly — everything routes through backend/.
- Preprocessing must be a single reusable function/class called identically at training time and inference time — do not fork the logic.
- When you finish or change a phase: update ONLY that phase's doc (Status + append a dated Changelog line), then update the one-line status in the Current Status table above. Do not rewrite unrelated docs.
- Keep each docs/*.md file scoped to its own phase — don't duplicate content that belongs in another phase's file; link to it instead. Anything that spans phases goes in docs/shared_decisions.md, not repeated in each file.

## Root Changelog (major milestones only — one line each, most recent first)
- 2026-09-26 — Serving switched to a single model (`gru_multitask_rmsprop_big`) for both heads via an explicit tie-break, replacing the per-head composite that was winning by 0.0002 macro-F1. The quality gate's confidence cut-off is now measured per model during calibration instead of hard-coded at 0.50 — the constant had silently started holding back 15.6% of short complaints instead of 9.0% at identical accuracy. Calibration for the served model: ECE 0.061 → 0.011, so 0.85 confidence now means 86% accuracy rather than 73%. Selection refuses interrupted and reduced-budget checkpoints. Stale NER organisation columns regenerated into a sidecar (39% of rows were wrong). Oversampling and hyperparameter-search tooling built but deliberately not run. 170 automated tests passing.
- 2026-09-26 — Second wave of training experiments. Live progress bar added (`python -m nlp.training.monitor`). RMSprop on the GRU gave the best department macro-F1 so far (0.8166) and reversed the FFNN-based optimizer conclusion; larger capacity and focal loss both improved the urgency head. Found and fixed a defect where `--attention-heads` and `--pretrained-embeddings` were parsed but never passed to the model, which had silently turned two experiments into duplicates of each other — a model built from a config is now verified against that config and fails loudly otherwise (`tests/test_model_configuration.py`). The three affected runs are being re-run. 143 automated tests passing.
- 2026-09-25 — Full product complete and running end to end. All 7 model runs trained and evaluated on the held-out test split; production serving is a per-head composite (department from `lstm_multitask`, urgency from `gru_multitask`). Live prediction service, FastAPI backend, SQLite persistence and web UI built and verified in a browser. Placeholder POS tagger and ALL-CAPS NER false positives fixed. Input-quality gate added (gibberish stripping + "Human Review" routing) after manual testing showed junk input classified at 89.7% confidence. 110 automated tests passing. Run with `python -m uvicorn backend.main:app --reload`.
- 2026-09-11 — NER, Information Extraction, and Semantic Analysis phases complete. Final handoff dataset (`datasets/processed/Consumer_Complaints_nlp_final.csv`, 199,950 rows) generated for ML training. `NLPPipeline` (nlp/pipeline.py) integration bug fixed jointly with Nidhi — see docs/shared_decisions.md.
- 2026-09-05 — POS Tagging implementation complete
- 2026-09-05 — EDA + preprocessing pipeline complete