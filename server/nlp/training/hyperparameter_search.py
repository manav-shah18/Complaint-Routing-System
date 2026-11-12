"""
Systematic hyperparameter search for the sequence models.

Why this exists
---------------
Every number in the baseline recipe - hidden 128, embedding 100, dropout 0.3,
lr 1e-3, loss weights 0.7/0.3 - was a sensible default, never a searched
optimum. `docs/training_and_optimization.md` said so plainly as an open item.
The one hyperparameter that was varied by hand (capacity) turned out to matter
more than any architecture change, which is reason enough to look properly.

Why random search rather than a grid
------------------------------------
A grid over 5 hyperparameters at 3 values each is 243 runs. At roughly 4.5
minutes per epoch on this 4GB laptop GPU that is weeks. Random search finds
good configurations in far fewer trials than a grid when only some
hyperparameters matter (Bergstra & Bengio, 2012), and that is exactly the
situation here - capacity mattered, the LR schedule and attention heads did
not.

Honesty about the budget
------------------------
Trials run at a REDUCED epoch budget (default 4 instead of 8), so a trial's
score is not comparable to a full 8-epoch baseline and this script never claims
it is. The search ranks configurations against each other; the winner is then
retrained at full length by the caller, and only that number goes in the docs.
Early epochs are a decent but imperfect proxy for final rank - a configuration
that starts slowly and finishes strongly can be missed. That limitation is
recorded rather than hidden.

Selection uses VALIDATION macro-F1 only. The test split is never touched here.

Usage:
    python -m server.nlp.training.hyperparameter_search --trials 10
    python -m server.nlp.training.hyperparameter_search --trials 6 --epochs 3
    python -m server.nlp.training.hyperparameter_search --resume   # skip finished trials
"""

import argparse
import csv
import json
import os
import random
import time
import traceback

SAVED_MODELS_DIR = "server/nlp/saved_models"
RESULTS_PATH = os.path.join(SAVED_MODELS_DIR, "hyperparameter_search.csv")

# The space to sample from. Chosen around the region that already worked
# (hidden 256 / embedding 200 was the best full run) rather than spanning
# everything, so a small number of trials is still informative.
SEARCH_SPACE = {
    "hidden_dim": [128, 192, 256, 320],
    "embedding_dim": [100, 150, 200, 300],
    "dropout": [0.2, 0.3, 0.4, 0.5],
    "lr": [3e-4, 5e-4, 1e-3, 2e-3],
    "optimizer": ["adam", "rmsprop"],
    "w_dept": [0.6, 0.7, 0.8],
}


def sample_config(rng: random.Random) -> dict:
    return {key: rng.choice(values) for key, values in SEARCH_SPACE.items()}


def config_key(config: dict) -> str:
    """Stable identity for a config, so --resume can skip what already ran."""
    return json.dumps(config, sort_keys=True)


def load_previous() -> dict:
    if not os.path.exists(RESULTS_PATH):
        return {}
    done = {}
    with open(RESULTS_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done[row["config_key"]] = row
    return done


def append_result(row: dict) -> None:
    exists = os.path.exists(RESULTS_PATH)
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_trial(index: int, total: int, config: dict, epochs: int, model_type: str) -> dict:
    """One trial. Returns the row to record; never raises, so one bad config
    cannot abandon the rest of the search."""
    from server.nlp.training import config as cfg
    from server.nlp.training.train import train_model

    overrides = {
        "hidden_dim": config["hidden_dim"],
        "embedding_dim": config["embedding_dim"],
        "dropout": config["dropout"],
        "lr": config["lr"],
        "optimizer": config["optimizer"],
        "epochs": epochs,
        "dynamic_padding": True,
    }

    # Loss weights live in a module-level dict that train_model reads directly,
    # so this is the one knob that has to be set around the call rather than
    # passed in. Restored afterwards so trials cannot leak into each other.
    original_weights = dict(cfg.MULTI_TASK_LOSS_WEIGHTS)
    cfg.MULTI_TASK_LOSS_WEIGHTS["w_dept"] = config["w_dept"]
    cfg.MULTI_TASK_LOSS_WEIGHTS["w_urgency"] = round(1.0 - config["w_dept"], 4)

    print("\n" + "=" * 76)
    print(f" TRIAL {index}/{total}   " + "  ".join(f"{k}={v}" for k, v in config.items()))
    print("=" * 76)

    started = time.time()
    row = {
        "trial": index,
        **config,
        "w_urgency": cfg.MULTI_TASK_LOSS_WEIGHTS["w_urgency"],
        "epochs": epochs,
        "val_dept_macro_f1": "",
        "elapsed_min": "",
        "status": "",
        "config_key": config_key(config),
    }

    try:
        best_f1 = train_model(
            model_type=model_type,
            multi_task=True,
            optimizer_name=config["optimizer"],
            lr=config["lr"],
            epochs=epochs,
            overrides=overrides,
            # A shared suffix: the search produces a ranking, not checkpoints
            # worth keeping, so trials overwrite each other instead of leaving
            # one .pt per trial. Anything named *_hpsearch is excluded from
            # production selection - these are short-budget trials and must
            # never be servable (nlp/training/select_production_model.py).
            suffix="hpsearch",
        )
        row["val_dept_macro_f1"] = round(float(best_f1), 6)
        row["status"] = "ok"
    except Exception as exc:                                  # noqa: BLE001
        row["status"] = f"failed: {type(exc).__name__}: {exc}"
        print(f"TRIAL {index} FAILED:\n{traceback.format_exc()}")
    finally:
        cfg.MULTI_TASK_LOSS_WEIGHTS.clear()
        cfg.MULTI_TASK_LOSS_WEIGHTS.update(original_weights)

    row["elapsed_min"] = round((time.time() - started) / 60, 1)
    return row


def report(rows: list, epochs: int) -> None:
    done = [r for r in rows if r.get("status") == "ok" and r.get("val_dept_macro_f1") != ""]
    if not done:
        print("\nNo successful trials to report.")
        return

    done.sort(key=lambda r: float(r["val_dept_macro_f1"]), reverse=True)
    print("\n" + "=" * 96)
    print(f" SEARCH RESULTS - validation department macro-F1 at {epochs} epochs")
    print(" NOT comparable to the 8-epoch baselines; use this only to rank configs.")
    print("=" * 96)
    header = f"{'rank':>4s} {'F1':>8s} {'hidden':>7s} {'emb':>5s} {'drop':>5s} {'lr':>7s} {'optim':>8s} {'w_dept':>7s} {'min':>6s}"
    print(header)
    for rank, r in enumerate(done, 1):
        print(f"{rank:>4d} {float(r['val_dept_macro_f1']):>8.4f} {r['hidden_dim']:>7} {r['embedding_dim']:>5} "
              f"{r['dropout']:>5} {float(r['lr']):>7.4f} {str(r['optimizer']):>8s} {r['w_dept']:>7} "
              f"{r['elapsed_min']:>6}")

    best = done[0]
    print("\nBest configuration found:")
    for key in SEARCH_SPACE:
        print(f"  {key:15s} {best[key]}")
    print("\nRetrain it at the full epoch budget before quoting any number:")
    print(f"  python -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \\")
    print(f"      --hidden-dim {best['hidden_dim']} --embedding-dim {best['embedding_dim']} \\")
    print(f"      --optimizer {best['optimizer']} --lr {best['lr']} --suffix hpbest")
    print("\nDropout and the loss weights are not CLI flags - set them in")
    print("nlp/training/config.py before that run, or the retrain will not match.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10, help="How many configurations to sample.")
    parser.add_argument("--epochs", type=int, default=4, help="Epoch budget per trial.")
    parser.add_argument("--model_type", choices=["lstm", "gru"], default="gru")
    parser.add_argument("--seed", type=int, default=42, help="Seeds the sampling, so a search is reproducible.")
    parser.add_argument("--resume", action="store_true",
                        help="Skip configurations already recorded in the results CSV.")
    parser.add_argument("--report-only", action="store_true", help="Print the table for completed trials and exit.")
    parser.add_argument("--retrain-best-epochs", type=int, default=None,
                        help="After searching, retrain the winning config at this epoch budget "
                             "(suffix 'hpbest'). Only this full-length run is quotable.")
    args = parser.parse_args()

    previous = load_previous()

    if args.report_only:
        report(list(previous.values()), args.epochs)
        return

    rng = random.Random(args.seed)
    # Sample distinct configurations; the space has 4*4*4*4*2*3 = 1,536 points,
    # so a handful of retries is enough to avoid duplicates.
    configs, seen = [], set()
    attempts = 0
    while len(configs) < args.trials and attempts < args.trials * 50:
        candidate = sample_config(rng)
        key = config_key(candidate)
        attempts += 1
        if key in seen:
            continue
        seen.add(key)
        if args.resume and key in previous:
            print(f"Skipping already-completed config: {candidate}")
            continue
        configs.append(candidate)

    print(f"Running {len(configs)} trial(s) at {args.epochs} epochs each on {args.model_type}.")
    print(f"Results append to {RESULTS_PATH} after every trial, so an interrupted")
    print("search keeps what it finished (re-run with --resume).")

    rows = list(previous.values())
    for index, config in enumerate(configs, 1):
        row = run_trial(index, len(configs), config, args.epochs, args.model_type)
        append_result(row)
        rows.append(row)
        report(rows, args.epochs)   # after each trial, so an interrupted run still informs

    print("\nSEARCH COMPLETE")

    if args.retrain_best_epochs:
        retrain_best(rows, args.model_type, args.retrain_best_epochs)


def retrain_best(rows: list, model_type: str, epochs: int) -> None:
    """
    Retrain the winning configuration at the full epoch budget.

    The search ranks at a reduced budget, so its scores are not comparable to
    the project's 8-epoch baselines. This run is - and it is the only one whose
    number belongs in the docs.
    """
    from server.nlp.training.train import train_model

    done = [r for r in rows if r.get("status") == "ok" and r.get("val_dept_macro_f1") != ""]
    if not done:
        print("Nothing to retrain: no successful trials.")
        return

    best = max(done, key=lambda r: float(r["val_dept_macro_f1"]))
    config = {
        "hidden_dim": int(best["hidden_dim"]),
        "embedding_dim": int(best["embedding_dim"]),
        "dropout": float(best["dropout"]),
        "lr": float(best["lr"]),
        "optimizer": str(best["optimizer"]),
        "w_dept": float(best["w_dept"]),
    }

    print("\n" + "=" * 76)
    print(f" RETRAINING THE SEARCH WINNER AT {epochs} EPOCHS")
    print(f" searched score {float(best['val_dept_macro_f1']):.4f} at {best['epochs']} epochs "
          "(not comparable to full runs)")
    print(" " + "  ".join(f"{k}={v}" for k, v in config.items()))
    print("=" * 76)

    full_f1 = train_model(
        model_type=model_type,
        multi_task=True,
        optimizer_name=config["optimizer"],
        lr=config["lr"],
        epochs=epochs,
        overrides={**config, "epochs": epochs, "dynamic_padding": True},
        suffix="hpbest",
    )
    print(f"\nFull-length validation department macro-F1: {full_f1:.4f}")
    print("Compare this against the baselines in docs/training_and_optimization.md;")
    print("the search score above must not be compared with them.")


if __name__ == "__main__":
    main()
