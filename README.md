# Complaint Routing System

Type a customer complaint into a web page. The system cleans it with an NLP
pipeline, runs a deep-learning model over it, and decides **which department
should handle it** and **how urgent it is** — showing its working at every step.

Built on ~200,000 real CFPB (US Consumer Financial Protection Bureau)
consumer complaints.

---

## What it does

```
client/ (browser)                    server/ (everything else)
                                      ─────────────────────────
complaint text
      │
      ▼
                                      NLP pipeline        clean text, POS tags,
                                      (nlp/pipeline.py)   named entities (banks),
                                            │             money/dates/order IDs,
                                            ▼             urgency keywords
                                      Deep-learning model BiGRU/BiLSTM + attention
                                      (nlp/model_architecture/) → dept probs (+ urgency)
                                            │
                                            ▼
                                      Routing decision    department + urgency +
                                      (nlp/routing_logic/) confidence + queue status
                                            │
                                            ▼
                                      FastAPI (backend/) ──► MongoDB (database/)
                                            │
      ◄─────────────────────────────────────
Web UI (form + NLP panel + DL panel + history)
```

`client/` never talks to `server/nlp/` or `server/database/` directly — every
request goes through `server/backend/`'s HTTP API. See Project layout below
for the full picture.

### The 8 departments

Complaints are routed to one of eight departments, consolidated from CFPB's
18 overlapping raw `Product` values:

| Department | Share of dataset |
|---|---|
| Debt Collection | 24.0% |
| Credit Reporting & Disputes | 23.1% |
| Mortgage & Housing Loans | 18.3% |
| Card Services | 11.8% |
| Banking Operations | 8.5% |
| Student Loans | 6.7% |
| Consumer & Personal Loans | 6.4% |
| Money Transfers & Digital Services | 1.2% |

Urgency is **Low / Medium / High**. ⚠️ See [Known limitations](#known-limitations)
— urgency labels are a rule-based heuristic, not human-verified truth.

---

## Setup

Requires **Python 3.10+**. A GPU is optional (training is ~6x faster with one).

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Then download the two model/data packs the NLP pipeline needs:

```bash
# spaCy model used for named-entity recognition and sentence vectors
python -m spacy download en_core_web_md

# NLTK data used for tokenizing, POS tagging, stopwords and lemmatizing
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4']]"
```

### Database (MongoDB)

Complaint history is stored in MongoDB, not a bundled file, so you need a
MongoDB server (`mongod`) reachable at `mongodb://127.0.0.1:27017/` (or set
`COMPLAINTS_MONGO_URI` to point elsewhere). Two ways to get one running:

1. **Install MongoDB Community Server** and start it however you prefer
   (as a Windows service, `brew services start mongodb-community` on macOS,
   or your distro's package). This project does not require it to run as an
   OS service — starting `mongod` directly also works, e.g.:
   ```bash
   mongod --dbpath ./server/database/mongo_data --logpath ./server/database/mongo_log/mongod.log --port 27017 --bind_ip 127.0.0.1
   ```
   (`mongo_data`/`mongo_log` are gitignored — created automatically, safe to
   delete to reset the database.)
2. Point `COMPLAINTS_MONGO_URI` at any other MongoDB instance you already
   have (a cloud Atlas free tier works too).

**To watch complaints appear live** as they're submitted through the UI,
install [MongoDB Compass](https://www.mongodb.com/products/compass), connect
to `mongodb://127.0.0.1:27017/`, and open the `complaint_routing` database →
`complaints` collection. Compass's refresh button (or its own live-update
view) shows new documents as they're inserted — no extra setup needed, since
every field the API returns is already stored as a native document, not an
encoded string.

If you have existing complaint history in the older SQLite file
(`server/database/complaints.db`, from before this project used MongoDB), migrate it
once with:
```bash
python -m server.database.migrate_sqlite_to_mongo
```

---

## Running the product

**New to the project? Follow [START.md](START.md)**, a step-by-step setup
for a fresh PC.

The trained model ships with the repo: the five files the app serves from
(`gru_multitask_rmsprop_big_noweights_seed7_best.pt`, `vocab.json`,
`production_model.json`, `calibration.json`, `urgency_adjustment.json` in
`server/nlp/saved_models/`) are committed, so no training or file-sharing is
needed. Every other checkpoint and training output stays local (gitignored).

```bash
python run.py
```

`run.py` starts a local `mongod` if MongoDB isn't already reachable (and
stops it on Ctrl+C), moves to the next free port if 8000 is busy, then runs
the server with auto-reload. Options: `--port N`, `--no-reload`. The manual
equivalent, with MongoDB already running, is:

```bash
python -m uvicorn server.backend.main:app --reload
```

> Use `python -m uvicorn`, not bare `uvicorn`. On Windows, pip installs
> console scripts into a user `Scripts\` folder that is often not on PATH,
> which gives `'uvicorn' is not recognized as ... a cmdlet`. Running it as a
> module always works because it uses the same interpreter as `python`.

Then open **http://127.0.0.1:8000** for the UI, or
**http://127.0.0.1:8000/docs** for interactive API documentation.

The server starts even with no trained model — the UI will say so, and
prediction endpoints return `503` with instructions.

---

## Training from scratch

You need `datasets/processed/Consumer_Complaints_nlp_final.csv` (~1.9 GB).
It is **not** in git — it is too large for GitHub, so get it from the NLP
team directly and put it in `datasets/processed/`.

```bash
# 1. Build train/validation/test splits, vocabulary, and class weights (~5 min)
python -m server.nlp.training.prepare_data

# 2. Train. Start with the fast baseline to check everything works (~6 min)
python -m server.nlp.training.train --model_type ffnn

# 3. Train the real models (~35 min each on a laptop GPU)
python -m server.nlp.training.train --model_type lstm
python -m server.nlp.training.train --model_type gru
python -m server.nlp.training.train --model_type gru --multi_task

# Or run every experiment the docs report on, back to back:
bash server/nlp/training/run_all_experiments.sh

# Watch progress live (updates in place, works across terminals/sessions):
python -m server.nlp.training.monitor         # Ctrl+C stops watching, training continues

# Or a one-shot text summary:
python -m server.nlp.training.status          # add --watch to refresh until done

# 4. Pick the production model(s) - best checkpoint per head
python -m server.nlp.training.select_production_model

# 5. Final numbers on the held-out test set
python -m server.nlp.evaluation.evaluate --compare ffnn lstm gru gru_multitask
```

Reports and confusion matrices are written to `server/nlp/evaluation/reports/`.

### Reproducibility

Training seeds Python, NumPy and PyTorch (`RANDOM_SEED = 42`), and the
train/validation/test split is deterministic (`random_state=42`), so
re-running a command reproduces its numbers.

---

## Tests

```bash
python -m pytest tests/ -q
```

Covers preprocessing, POS tagging, NER filtering, information extraction,
the department/urgency taxonomy, routing logic, the prediction service, all
API endpoints, and the database layer. Tests that need a trained model skip
themselves (with an explanation) if no checkpoint exists yet.

---

## API

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Is the service up, which model is loaded, how many complaints stored |
| `POST` | `/predict` | Classify and route a complaint **without** saving it |
| `POST` | `/complaints` | Classify, route **and** save the complaint |
| `GET` | `/complaints` | Complaint history, newest first (`?limit=`, `?offset=`) |
| `GET` | `/complaints/{id}` | One saved complaint with its full decision |

### Example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"complaint":"Wells Fargo keeps calling me about a debt I already paid off. They refuse to verify it."}'
```

```json
{
  "status": "success",
  "department": "Debt Collection",
  "department_confidence": 0.684,
  "department_probabilities": { "Debt Collection": 0.684, "Credit Reporting & Disputes": 0.071, "...": 0.0 },
  "urgency": "Low",
  "urgency_confidence": null,
  "urgency_probabilities": null,
  "urgency_source": "heuristic_fallback",
  "entities": [{ "text": "Wells Fargo", "label": "ORG", "start": 0, "end": 11 }],
  "order_ids": [],
  "extracted_information": {
    "money": [], "dates": [], "emails": [], "urls": [], "phone_numbers": [],
    "urgency_signals": { "has_urgency_keyword": false, "urgency_keyword_count": 0, "matched_keywords": [] }
  },
  "nlp_steps": {
    "clean_text": "wells fargo keeps calling me about a debt i already paid off ...",
    "processed_text": "wells fargo keep calling debt already paid refuse verify",
    "pos_tags": [["wells","NNS"], ["fargo","VBP"], ["keeps","NNS"], "..."],
    "linguistic_features": { "word_count": 17, "adjective_ratio": 0.0, "noun_ratio": 0.35, "verb_count": 4 }
  },
  "explanation": {
    "important_tokens": [{ "token": "debt", "weight": 0.41 }, { "token": "verify", "weight": 0.18 }],
    "attention_weights_available": true
  },
  "routing_status": "queued",
  "complaint_id": null
}
```

`urgency_source` is always either `"model"` (the model's own urgency head) or
`"heuristic_fallback"` (the keyword rule), so you can always tell where the
urgency number came from.

---

## Project layout

| Folder | Contains |
|---|---|
| **`client/`** | The entire browser-side app (plain HTML/CSS/JS, no build step). Talks only to `server/backend/`'s HTTP API — never touches `server/nlp/` or `server/database/` directly. |
| **`server/`** | Everything that runs on the machine, never shipped to a browser: |
| &nbsp;&nbsp;`server/backend/` | FastAPI app and request/response schemas. **No model logic.** |
| &nbsp;&nbsp;`server/nlp/` | All AI logic — preprocessing, POS, NER, embeddings, models, training, evaluation, routing, prediction service |
| &nbsp;&nbsp;`server/database/` | MongoDB collection access. **No NLP logic.** |
| `datasets/` | Raw, processed, and generated train/validation/test splits — not code, shared by `server/nlp/` |
| `docs/` | One markdown file per project phase — the detailed write-ups |
| `tests/` | Automated tests, spanning both `client/` (browser end-to-end) and `server/` (unit tests) |
| `notebooks/` | One-off exploration scripts, never imported by `server/` |

`client/` and `server/` are the two top-level code roots: nothing in `client/`
imports Python, and nothing in `server/` renders HTML. Inside `server/`, the
three subfolders are single-purpose layers (API, AI logic, persistence) that
never import each other's internals except through `server/backend/`, which
is the one place all three meet.

Start with [`CLAUDE.md`](CLAUDE.md) for project scope and conventions, and
[`docs/shared_decisions.md`](docs/shared_decisions.md) for the dated log of
cross-cutting decisions.

---

## How well does it work?

Measured on 19,995 held-out complaints the models never saw during training:

| Model | Department macro-F1 | Urgency macro-F1 |
|---|---|---|
| BiLSTM | **0.8168** | - |
| BiGRU + urgency head | 0.8123 | **0.8824** |
| BiLSTM + urgency head | 0.8111 | 0.8473 |
| BiGRU | 0.8088 | - |
| Feedforward baseline | 0.6716 | - |

Sequence models beat the feedforward baseline by ~14 points, because word
order matters: an averaged sentence vector cannot tell "did not receive my
refund" from "received my refund".

**The shipped system uses one model for both heads:**
`gru_multitask_rmsprop_big_noweights_seed7`, a multi-task BiGRU trained with
RMSprop and no class weights. It scores **0.8328 department macro-F1** on the
test split, significantly better than every earlier model in both
significance tests. The table above is the original 2026-09-25 comparison;
the full experiment history is in `docs/evaluation.md`.

**Urgency against real people.** The urgency numbers above measure agreement
with the keyword rule the model was trained on. Against 226 complaints
labelled by hand, the served model agrees 64.6% of the time and, weighted to
real traffic, catches only 35% of complaints a person calls High. Retraining
on 226 labels never beat it, so serving adds a fixed shift toward High
instead: urgent-complaint recall rises to **~59%** (95% CI 0.45-0.74) for a
1-point accuracy cost, with department routing unchanged. Reproduce or
change it with `python -m server.nlp.evaluation.urgency_adjustment`.

Optimizer comparison on the baseline: **Adam 0.6716 > RMSprop 0.6424 >
SGD 0.5881**.

## Handling junk input

The model always returns *some* department, so low-quality input is caught
before it reaches one:

- **Gibberish is stripped** before classification, while real names are
  protected (via the trained vocabulary, capitalization, and detected
  entities) - so "Navient" and "Truist" survive but "afhsvbuccnaoicnqd" does
  not.
- **Anything still doubtful goes to "Human Review"** rather than a
  department - too few words, too many unrecognised words, or confidence
  below 0.57 (measured per model during calibration: below it the served
  model is right only ~47% of the time). The model's own guess is kept and
  shown as a suggestion.

## Known limitations

1. **Urgency is the weakest part.** CFPB data has no urgency field, so the
   model learned from a keyword/category rule (`server/nlp/labels/taxonomy.py`).
   Checked against 226 human labels it agrees ~63% of the time; it still
   misses many legal-threat complaints ("threatened to sue", "foreclosure")
   that a person would call High. Several hundred more human labels, drawn
   from the train split, are what would improve it - see `docs/evaluation.md`.
2. **Department labels come from CFPB's own `Product` field**, which reflects
   how CFPB categorised the complaint, not necessarily how an individual
   company would route it internally.
3. **Named-entity recognition is off-the-shelf spaCy.** ALL-CAPS emphasis
   words are now filtered out (see `server/nlp/ner/ner_model.py`), but occasional
   odd entity spans still appear on unusual formatting.
4. **Only department confidence is calibrated.** Temperature scaling makes a
   0.85 department confidence mean "right ~85% of the time". Urgency
   confidence is not calibrated, and the High shift moves it further.
5. **`has_order_id` almost never fires** (15 rows in 200K). CFPB complaints
   are about loans and credit, not retail orders.
6. **The demo is not hardened for production** — CORS is open, there is no
   authentication, and MongoDB is running locally with no access control.
   Fine locally, not for the public internet.
