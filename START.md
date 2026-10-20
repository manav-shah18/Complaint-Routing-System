# Getting started

How to get the Complaint Routing System running on your own PC. About 20
minutes the first time, mostly downloads. After that, starting the app is
just `python run.py`. You do **not** need to train
anything: the trained model is in the repo.

## What you need first

| Tool | Why | Get it |
|---|---|---|
| **Python 3.10+** | Runs everything | python.org (tick "Add python to PATH" on Windows) |
| **Git** (+ Git LFS, optional) | Download the code | git-scm.com |
| **MongoDB Community Server** | Stores complaint history | mongodb.com/try/download/community |
| **MongoDB Compass** (optional) | See saved complaints live | Installed alongside MongoDB, or mongodb.com/products/compass |

A GPU is **not** needed. The model runs fine on a normal laptop CPU.

## 1. Get the code

```bash
git clone https://github.com/manav-shah18/Complaint-Routing-System.git
cd Complaint-Routing-System
git checkout Manav        # or uat, once Manav has been merged into it
```

Already cloned earlier? Then just pull:

```bash
git checkout Manav
git pull
```

**Check the model actually arrived.** This file should be about **18 MB**:

```
server/nlp/saved_models/gru_multitask_rmsprop_big_noweights_seed7_best.pt
```

If `server/nlp/saved_models/` only has a `.gitkeep`, you're on a branch
or commit from before the models were added. Pull again on the right branch.

> The two big CSVs under `datasets/` are stored with Git LFS and are only
> needed for **training**, not for running the app. If cloning is slow or
> fails on them, clone with `GIT_LFS_SKIP_SMUDGE=1 git clone ...`. The app
> still works.

## 2. Install the Python packages

From the project folder:

```bash
pip install -r requirements.txt
```

> **A virtual environment (`.venv`) is optional.** It keeps this project's
> packages separate from anything else on your PC. To use one, run these
> *before* `pip install`:
>
> ```bash
> python -m venv .venv
> # Windows (PowerShell)
> .\.venv\Scripts\Activate.ps1
> # macOS / Linux
> source .venv/bin/activate
> ```
>
> If you use one, activate it again in every new terminal before
> `python run.py`.

Then the two language-data downloads the NLP pipeline needs:

```bash
python -m spacy download en_core_web_md
python -c "import nltk; [nltk.download(p) for p in ['punkt','punkt_tab','averaged_perceptron_tagger_eng','stopwords','wordnet','omw-1.4']]"
```

> On Windows, if PowerShell refuses to run `Activate.ps1`, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again.

## 3. Run the app

```bash
python run.py
```

Open the address it prints, normally **http://127.0.0.1:8000**.

`run.py` takes care of the usual problems for you:
- **MongoDB not running?** It finds `mongod` and starts it (data in
  `server/database/mongo_data/`), then stops it again when you press Ctrl+C.
  If MongoDB is already running (e.g. installed as a Windows service), it
  just uses that.
- **Port 8000 busy?** It moves to the next free port and tells you which.

Options: `python run.py --port 8080`, `python run.py --no-reload`.

Once it's open:
- The banner at the top should say **"Model ready: gru_multitask_rmsprop_big_noweights_seed7"**.
- Click one of the example buttons, then **Route complaint**.
- API docs are at http://127.0.0.1:8000/docs.

**To watch complaints being saved:** open MongoDB Compass, connect to
`mongodb://127.0.0.1:27017/`, then open `complaint_routing` → `complaints`.

Your database starts empty. Complaint history is **per PC**: it isn't in
git, and you won't see other people's saved complaints.

### Running it by hand instead

`run.py` only wraps these two steps. If you'd rather run them yourself:

The app needs a MongoDB server at `mongodb://127.0.0.1:27017/`.

- **If you installed MongoDB as a Windows service** (the installer's
  default), it's already running. Nothing to do.
- **Otherwise**, start it yourself in a separate terminal and leave it open:

  ```bash
  mkdir server/database/mongo_data
  mkdir server/database/mongo_log
  mongod --dbpath ./server/database/mongo_data --logpath ./server/database/mongo_log/mongod.log --port 27017 --bind_ip 127.0.0.1
  ```

  On Windows, if `mongod` isn't found, use its full path, e.g.
  `"C:\Program Files\MongoDB\Server\8.2\bin\mongod.exe"`.
  It does not restart by itself after a reboot, so run it again each time.

Then start the server:

```bash
python -m uvicorn server.backend.main:app --reload
```

Use `python -m uvicorn`, not plain `uvicorn`. On Windows plain `uvicorn` is
often "not recognized".

## 4. (Optional) Check everything works

```bash
python -m pytest -q
```

Everything should pass. Tests need MongoDB running: start the app once with
`python run.py`, or start `mongod` by hand as above.

## Something's wrong?

| What you see | Cause | Fix |
|---|---|---|
| Banner says **"No trained model is loaded"** | Model files missing | Check step 1: the `.pt` file must exist and be ~18 MB. Then restart the server. |
| `run.py` says **"`mongod` was not found"** | MongoDB not installed, or installed somewhere unusual | Install MongoDB Community Server, or add its `bin` folder to PATH |
| `run.py` says **"MongoDB failed to start"** | Usually another `mongod` already using the same data folder | Close the other one; details in `server/database/mongo_log/mongod.log` |
| Server won't start: `ServerSelectionTimeoutError` / "connection refused" on 27017 (manual start only) | MongoDB not running | Use `python run.py`, or start `mongod` first |
| `Can't find model 'en_core_web_md'` | spaCy download skipped | Step 2, the `spacy download` line |
| `Resource punkt not found` (or similar NLTK error) | NLTK data skipped | Step 2, the `nltk.download` line |
| `[Errno 10048]` / "address already in use" (manual start only) | Something else is on port 8000 | Use `python run.py` (it picks a free port), or add `--port 8001` |
| `'uvicorn' is not recognized` | Scripts folder not on PATH | Use `python run.py`, or `python -m uvicorn ...` |
| `ModuleNotFoundError: No module named 'server'` | Run from the wrong folder | `cd` into the project folder (the one with `START.md`) first |

## Before you change things

- Read `CLAUDE.md` first. It has the folder map and the project's rules.
- `client/` is the browser UI (plain HTML/CSS/JS, no build step). It only
  talks to the server through the HTTP API.
- `server/` is everything else: `backend/` (API), `nlp/` (all AI logic),
  `database/` (MongoDB).
- **Don't edit `server/nlp/saved_models/` by hand.** Those files are
  written by the training/evaluation scripts.
- Work on your own branch and push it. Don't push straight to `uat` or `main`.
- More detail: `README.md` (overview, training from scratch, API) and
  `docs/` (one file per project phase).
