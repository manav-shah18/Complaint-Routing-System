# CLAUDE.md — Customer Complaint Routing System

## Project Scope
A NLP and Deep Learning pipeline that classifies customer complaints by category and urgency, then routes them to the appropriate department.

## NLP Topics Covered (checklist — update status as work lands)
- [x] Text Preprocessing & Tokenization — docs/preprocessing.md
- [x] POS Tagging — docs/pos_tagging.md
- [x] NER — docs/ner.md
- [x] Information Extraction — docs/information_extraction.md
- [x] Semantic Analysis — docs/semantic_analysis.md
- [ ] Text Classification — docs/model_architecture.md

## Deep Learning Topics Covered (checklist)
- [ ] Feedforward Neural Networks — docs/model_architecture.md
- [ ] LSTM — docs/model_architecture.md
- [ ] GRU — docs/model_architecture.md
- [ ] Word Embeddings — docs/word_embeddings.md
- [ ] Optimization Algorithms — docs/training_and_optimization.md

## Tech Stack
- Python
- beautifulsoup4==4.14.3
- contractions==0.1.73
- emoji==2.15.0
- nltk==3.9.2
- pandas==2.3.3
- spacy (en_core_web_md)

## Folder Map
- backend/   — API layer, never predicts, never trains
- nlp/       — all AI logic, one subfolder per NLP topic (see docs/)
- datasets/  — raw/processed/train/test/validation, source of truth, never edited
- frontend/  — UI only, talks only to backend
- database/  — schema + migrations
- docs/      — phase-by-phase documentation (this is where the detail lives)
- notebooks/ — experiments only, never imported by backend

## Current Status (update this table whenever a phase's status changes — this table IS the docs index)
| Phase | Status | Doc |
|---|---|---|
| Data Collection & EDA | Complete | docs/data_collection_and_eda.md |
| Preprocessing | Complete | docs/preprocessing.md |
| POS Tagging | Complete | docs/pos_tagging.md |
| NER | Complete | docs/ner.md |
| Information Extraction | Complete | docs/information_extraction.md |
| Semantic Analysis | Complete | docs/semantic_analysis.md |
| Word Embeddings | Not Started | docs/word_embeddings.md |
| Model Architecture | Not Started | docs/model_architecture.md |
| Training & Optimization | Not Started | docs/training_and_optimization.md |
| Evaluation | Not Started | docs/evaluation.md |
| Routing Logic | Not Started | docs/routing_logic.md |
| Deployment | Not Started | docs/deployment.md |

Cross-cutting decisions that don't belong to one phase live in `docs/shared_decisions.md`.

## Conventions for contributors and AI agents
- Read this file first. Only open the specific docs/*.md file relevant to the task at hand — do not re-read the whole repo for context.
- Never edit files in nlp/saved_models/ by hand — those are training output only.
- Never let backend/ contain model logic, and never let frontend/ call nlp/ or database/ directly — everything routes through backend/.
- Preprocessing must be a single reusable function/class called identically at training time and inference time — do not fork the logic.
- When you finish or change a phase: update ONLY that phase's doc (Status + append a dated Changelog line), then update the one-line status in the Current Status table above. Do not rewrite unrelated docs.
- Keep each docs/*.md file scoped to its own phase — don't duplicate content that belongs in another phase's file; link to it instead. Anything that spans phases goes in docs/shared_decisions.md, not repeated in each file.

## Root Changelog (major milestones only — one line each, most recent first)
- 2026-09-11 — NER, Information Extraction, and Semantic Analysis phases complete. Final handoff dataset (`datasets/processed/Consumer_Complaints_nlp_final.csv`, 199,950 rows) generated for ML training. `NLPPipeline` (nlp/pipeline.py) integration bug fixed jointly with Nidhi — see docs/shared_decisions.md.
- 2026-09-05 — POS Tagging implementation complete
- 2026-09-05 — EDA + preprocessing pipeline complete