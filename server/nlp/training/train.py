"""
Single parametrized training script for all three routing models — one file
rather than three near-duplicates (nlp/model_architecture/ already keeps the
architectures themselves from duplicating logic; this does the same for the
training loop).

Usage:
    python -m server.nlp.training.train --model_type ffnn
    python -m server.nlp.training.train --model_type lstm
    python -m server.nlp.training.train --model_type gru
    python -m server.nlp.training.train --model_type gru --multi_task
    python -m server.nlp.training.train --model_type ffnn --optimizer sgd --lr 0.01

Saves the best (by val department macro-F1) checkpoint to
nlp/saved_models/{model_type}[_multitask]_best.pt and a per-epoch metrics
log to nlp/saved_models/{model_type}[_multitask]_training_log.csv.
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy
from server.nlp.model_architecture.attention import MultiHeadAdditiveAttention
from server.nlp.model_architecture.ffnn_model import FFNNClassifier
from server.nlp.model_architecture.gru_model import GRUClassifier
from server.nlp.model_architecture.lstm_model import LSTMClassifier
from server.nlp.training import config as cfg
from server.nlp.training.datasets import (
    ComplaintEmbeddingDataset,
    ComplaintSequenceDataset,
    dynamic_pad_collate,
)
from server.nlp.training.losses import MultiTaskLoss

SAVED_MODELS_DIR = "server/nlp/saved_models"
SPLIT_DIRS = {"train": "datasets/train", "validation": "datasets/validation"}

MODEL_CONFIGS = {"ffnn": cfg.FFNN_CONFIG, "lstm": cfg.LSTM_CONFIG, "gru": cfg.GRU_CONFIG}


RANDOM_SEED = 42


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Fixed seeds so a re-run of the same command reproduces the same numbers."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_optimizer(name: str, params, lr: float):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")


def load_class_weights(device: torch.device):
    with open(os.path.join(SAVED_MODELS_DIR, "class_weights.json"), "r", encoding="utf-8") as f:
        weights = json.load(f)
    dept_w = torch.tensor(weights["department"], dtype=torch.float32, device=device)
    urgency_w = torch.tensor(weights["urgency"], dtype=torch.float32, device=device)
    return dept_w, urgency_w


def build_sampler(train_ds):
    """
    Draw small departments more often, so a batch is closer to balanced.

    The smallest department (Money Transfers & Digital Services: 1,991 training
    rows - 2,488 across the whole dataset - against Debt Collection's 38,329, a
    ~19:1 imbalance) is simply seen far less often than the rest, and its recall
    is the weakest of the eight.
    Inverse-frequency sampling with replacement equalises how often each
    department is drawn per epoch.

    This stacks with the inverse-frequency class weights already in the loss.
    Two corrections for one imbalance can overshoot - over-predicting the rare
    class and hurting overall macro-F1 - which is exactly why
    `--no-class-weights` exists: it lets the two be measured apart instead of
    assumed to combine.
    """
    from torch.utils.data import WeightedRandomSampler

    labels = train_ds.df["department"].map(taxonomy.department_to_index).to_numpy()
    counts = np.bincount(labels, minlength=len(taxonomy.DEPARTMENTS))
    per_sample = 1.0 / counts[labels]

    print("Oversampling small departments (inverse-frequency, with replacement):")
    for index, name in enumerate(taxonomy.DEPARTMENTS):
        print(f"  {name:36s} {counts[index]:6d} rows -> drawn ~{100 / len(counts):.1f}% of the time")

    return WeightedRandomSampler(
        weights=torch.as_tensor(per_sample, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def build_dataloaders(model_type: str, batch_size: int, dynamic_padding: bool = False,
                      oversample: bool = False):
    if model_type == "ffnn":
        train_ds = ComplaintEmbeddingDataset(
            os.path.join(SPLIT_DIRS["train"], "complaints_train.csv"),
            os.path.join(SPLIT_DIRS["train"], "embeddings_train.npy"),
        )
        val_ds = ComplaintEmbeddingDataset(
            os.path.join(SPLIT_DIRS["validation"], "complaints_validation.csv"),
            os.path.join(SPLIT_DIRS["validation"], "embeddings_validation.npy"),
        )
    else:
        fe = FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json"))
        train_ds = ComplaintSequenceDataset(os.path.join(SPLIT_DIRS["train"], "complaints_train.csv"), fe)
        val_ds = ComplaintSequenceDataset(os.path.join(SPLIT_DIRS["validation"], "complaints_validation.csv"), fe)

    collate = dynamic_pad_collate if (dynamic_padding and model_type != "ffnn") else None
    # A sampler decides the order itself, so shuffle must be off when one is used.
    sampler = build_sampler(train_ds) if oversample else None
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=0, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate)
    return train_loader, val_loader


def _load_pretrained(model_cfg: dict):
    """Pretrained embedding matrix, if this run asked for one."""
    if not model_cfg.get("pretrained_embeddings"):
        return None
    path = os.path.join(SAVED_MODELS_DIR, "pretrained_embeddings.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Build it first: python -m server.nlp.word_embeddings.pretrained"
        )
    matrix = np.load(path)
    if matrix.shape[1] != model_cfg["embedding_dim"]:
        raise ValueError(
            f"Pretrained vectors are {matrix.shape[1]}-dim but embedding_dim is "
            f"{model_cfg['embedding_dim']}. Pass --embedding-dim {matrix.shape[1]}."
        )
    print(f"Initialising embeddings from {path} {matrix.shape}")
    return matrix


def _assert_config_took_effect(model, model_cfg: dict, attention_heads: int) -> None:
    """
    Fail loudly if a requested option did not reach the model.

    An earlier version of build_model accepted --attention-heads and
    --pretrained-embeddings on the command line but never passed them to the
    constructor. The runs still completed and still logged plausible metrics,
    so two experiments silently trained the identical model under different
    names. Checking the model that was actually built means a dropped option
    now stops the run instead of producing a believable number.
    """
    if attention_heads > 1 and not isinstance(model.attention, MultiHeadAdditiveAttention):
        raise RuntimeError(
            f"attention_heads={attention_heads} was requested but the model built a "
            f"{type(model.attention).__name__} - the option did not reach the model."
        )
    if model_cfg.get("pretrained_embeddings"):
        matrix = np.load(os.path.join(SAVED_MODELS_DIR, "pretrained_embeddings.npy"))
        built = model.embedding.weight[1].detach().cpu().numpy()  # row 0 is PAD, deliberately zeroed
        if not np.allclose(built, matrix[1], atol=1e-6):
            raise RuntimeError(
                "pretrained_embeddings was requested but the embedding layer does not "
                "contain the pretrained matrix - the option did not reach the model."
            )


def build_model(model_type: str, model_cfg: dict, multi_task: bool, device: torch.device):
    if model_type == "ffnn":
        # The FFNN reads the fixed 300-dim spaCy vector, so it has no embedding
        # layer and no attention. Refuse these flags rather than ignore them.
        for unsupported in ("attention_heads", "pretrained_embeddings"):
            if model_cfg.get(unsupported):
                raise ValueError(
                    f"{unsupported} has no meaning for the FFNN baseline (no embedding "
                    "layer, no attention over time). Use --model_type lstm or gru."
                )
        model = FFNNClassifier(dropout=model_cfg["dropout"])
    else:
        vocab_size = len(FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json")).vocab)
        cls = LSTMClassifier if model_type == "lstm" else GRUClassifier
        attention_heads = int(model_cfg.get("attention_heads", 1))
        model = cls(
            vocab_size=vocab_size,
            embedding_dim=model_cfg["embedding_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            multi_task=multi_task,
            dropout=model_cfg["dropout"],
            attention_heads=attention_heads,
            pretrained_embeddings=_load_pretrained(model_cfg),
        )
        _assert_config_took_effect(model, model_cfg, attention_heads)
        print(f"Model: {cls.__name__} embedding_dim={model_cfg['embedding_dim']} "
              f"hidden_dim={model_cfg['hidden_dim']} attention={type(model.attention).__name__}"
              f"({attention_heads} head{'s' if attention_heads > 1 else ''}) "
              f"multi_task={multi_task}")
    return model.to(device)


def run_epoch(model, loader, loss_fn, optimizer, device, model_type: str, train: bool):
    model.train() if train else model.eval()

    all_dept_preds, all_dept_labels = [], []
    all_urgency_preds, all_urgency_labels = [], []
    total_loss, n_batches = 0.0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            if model_type == "ffnn":
                embeddings, dept_labels, urgency_labels = batch
                embeddings, dept_labels, urgency_labels = (
                    embeddings.to(device),
                    dept_labels.to(device),
                    urgency_labels.to(device),
                )
                output = model(embeddings)
            else:
                sequences, lengths, dept_labels, urgency_labels = batch
                sequences, lengths, dept_labels, urgency_labels = (
                    sequences.to(device),
                    lengths.to(device),
                    dept_labels.to(device),
                    urgency_labels.to(device),
                )
                output = model(sequences, lengths)

            loss, _ = loss_fn(output.department_logits, output.urgency_logits, dept_labels, urgency_labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

            all_dept_preds.extend(output.department_logits.argmax(dim=1).cpu().tolist())
            all_dept_labels.extend(dept_labels.cpu().tolist())
            if output.urgency_logits is not None:
                all_urgency_preds.extend(output.urgency_logits.argmax(dim=1).cpu().tolist())
                all_urgency_labels.extend(urgency_labels.cpu().tolist())

    metrics = {
        "loss": total_loss / max(n_batches, 1),
        "dept_accuracy": accuracy_score(all_dept_labels, all_dept_preds),
        "dept_macro_f1": f1_score(all_dept_labels, all_dept_preds, average="macro", zero_division=0),
    }
    if all_urgency_preds:
        metrics["urgency_accuracy"] = accuracy_score(all_urgency_labels, all_urgency_preds)
        metrics["urgency_macro_f1"] = f1_score(all_urgency_labels, all_urgency_preds, average="macro", zero_division=0)
    return metrics


def train_model(model_type: str, multi_task: bool, optimizer_name: str = None, lr: float = None,
                epochs: int = None, overrides: dict = None, suffix: str = None, seed: int = None):
    seed = RANDOM_SEED if seed is None else seed
    set_seed(seed)
    device = get_device()
    print(f"Device: {device} (seed={seed})")

    model_cfg = dict(MODEL_CONFIGS[model_type])
    if optimizer_name:
        model_cfg["optimizer"] = optimizer_name
    if lr:
        model_cfg["lr"] = lr
    if epochs:
        model_cfg["epochs"] = epochs
    if overrides:
        model_cfg.update(overrides)

    if multi_task and model_type == "ffnn":
        raise ValueError("Multi-task head is only defined for lstm/gru, not the ffnn baseline.")

    run_name = f"{model_type}_multitask" if multi_task else model_type
    # Optimizer-ablation runs get their own name so they never overwrite the
    # main (Adam) checkpoint and log for that architecture.
    if optimizer_name and optimizer_name != MODEL_CONFIGS[model_type]["optimizer"]:
        run_name = f"{run_name}_{optimizer_name}"
    if suffix:
        run_name = f"{run_name}_{suffix}"
    print(f"\n=== Training {run_name} === config={model_cfg}")

    train_loader, val_loader = build_dataloaders(
        model_type, model_cfg["batch_size"],
        dynamic_padding=model_cfg.get("dynamic_padding", False),
        oversample=model_cfg.get("oversample", False),
    )
    model = build_model(model_type, model_cfg, multi_task, device)

    if model_cfg.get("class_weights", True):
        dept_weights, urgency_weights = load_class_weights(device)
    else:
        print("Class weights disabled: plain (unweighted) cross-entropy.")
        dept_weights, urgency_weights = None, None
    # Loss weights default to the project values but can be overridden per run,
    # so a hyperparameter search winner can be retrained exactly as searched.
    loss_weights = dict(cfg.MULTI_TASK_LOSS_WEIGHTS)
    if "w_dept" in model_cfg:
        loss_weights["w_dept"] = model_cfg["w_dept"]
        loss_weights["w_urgency"] = round(1.0 - model_cfg["w_dept"], 4)
    loss_fn = MultiTaskLoss(
        department_class_weights=dept_weights,
        urgency_class_weights=urgency_weights,
        focal_gamma=model_cfg.get("focal_gamma", 0.0),
        **loss_weights,
    )
    optimizer = build_optimizer(model_cfg["optimizer"], model.parameters(), model_cfg["lr"])

    # Halve the learning rate when validation macro-F1 stops improving.
    #
    # Patience is configurable because the default of 1 is too slow for an
    # 8-epoch budget: the first run reduced the LR only after the final epoch,
    # so the schedule never influenced any training and the experiment
    # measured nothing. See docs/training_and_optimization.md.
    scheduler = None
    if model_cfg.get("lr_schedule"):
        patience = int(model_cfg.get("lr_schedule_patience", 1))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=patience
        )
        print(f"LR schedule: halve on plateau, patience={patience} epoch(s)")

    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    log_path = os.path.join(SAVED_MODELS_DIR, f"{run_name}_training_log.csv")
    checkpoint_path = os.path.join(SAVED_MODELS_DIR, f"{run_name}_best.pt")

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    log_rows = []

    for epoch in range(1, model_cfg["epochs"] + 1):
        start = time.time()
        train_metrics = run_epoch(model, train_loader, loss_fn, optimizer, device, model_type, train=True)
        val_metrics = run_epoch(model, val_loader, loss_fn, optimizer, device, model_type, train=False)
        elapsed = time.time() - start

        if scheduler is not None:
            scheduler.step(val_metrics["dept_macro_f1"])

        row = {"epoch": epoch, "elapsed_sec": round(elapsed, 1), "lr": optimizer.param_groups[0]["lr"]}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        log_rows.append(row)

        # Live progress for `python -m server.nlp.training.monitor`. Written every
        # epoch so a watcher in another terminal can see how far along a run
        # is; the training log CSV is only written when the run finishes.
        with open(os.path.join(SAVED_MODELS_DIR, f"{run_name}_progress.json"), "w", encoding="utf-8") as pf:
            json.dump({
                "run_name": run_name,
                "epoch": epoch,
                "total_epochs": model_cfg["epochs"],
                "elapsed_sec": round(elapsed, 1),
                "val_dept_macro_f1": val_metrics["dept_macro_f1"],
                "val_urgency_macro_f1": val_metrics.get("urgency_macro_f1"),
                "best_val_dept_macro_f1": max(best_val_f1, val_metrics["dept_macro_f1"]),
                "updated_at": time.time(),
            }, pf)

        print(
            f"epoch {epoch}/{model_cfg['epochs']} ({elapsed:.1f}s) "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_dept_acc={val_metrics['dept_accuracy']:.4f} val_dept_macroF1={val_metrics['dept_macro_f1']:.4f}"
            + (f" val_urgency_macroF1={val_metrics.get('urgency_macro_f1', float('nan')):.4f}" if multi_task else "")
        )

        if val_metrics["dept_macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["dept_macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_type": model_type,
                    "multi_task": multi_task,
                    "model_cfg": model_cfg,
                    "state_dict": model.state_dict(),
                    "val_dept_macro_f1": best_val_f1,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.EARLY_STOPPING_PATIENCE:
                print(f"Early stopping: no val macro-F1 improvement in {cfg.EARLY_STOPPING_PATIENCE} epochs.")
                break

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nBest val department macro-F1: {best_val_f1:.4f}")
    print(f"Checkpoint saved to {checkpoint_path}")
    print(f"Training log saved to {log_path}")
    return best_val_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["ffnn", "lstm", "gru"], required=True)
    parser.add_argument("--multi_task", action="store_true")
    parser.add_argument("--optimizer", choices=["adam", "sgd", "rmsprop"], default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dynamic-padding", action="store_true",
                        help="Pad each batch to its own longest sequence (faster, same result).")
    parser.add_argument("--lr-schedule", action="store_true",
                        help="Halve the LR when validation macro-F1 plateaus.")
    parser.add_argument("--lr-schedule-patience", type=int, default=None,
                        help="Epochs without val macro-F1 improvement before halving the LR "
                             "(default 1; use 0 for an 8-epoch budget).")
    parser.add_argument("--oversample", action="store_true",
                        help="Draw small departments more often (inverse-frequency sampling).")
    parser.add_argument("--no-class-weights", action="store_true",
                        help="Plain cross-entropy, so oversampling can be measured on its own.")
    parser.add_argument("--focal-gamma", type=float, default=None,
                        help="Focal loss gamma for the department head (0 = plain weighted CE).")
    parser.add_argument("--attention-heads", type=int, default=None,
                        help="Number of additive attention heads (1 = single-head).")
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--w-dept", type=float, default=None,
                        help="Department share of the multi-task loss (urgency gets the rest).")
    parser.add_argument("--pretrained-embeddings", action="store_true",
                        help="Seed the embedding layer from spaCy vectors (build with server.nlp.word_embeddings.pretrained).")
    parser.add_argument("--suffix", type=str, default=None,
                        help="Label appended to the run name, so variants never overwrite baselines.")
    parser.add_argument("--seed", type=int, default=None,
                        help=f"Random seed (default {RANDOM_SEED}). Use a different value to check "
                             "whether a result holds up on a second run, not just a re-run of the first.")
    args = parser.parse_args()

    overrides = {}
    if args.dynamic_padding:
        overrides["dynamic_padding"] = True
    if args.lr_schedule:
        overrides["lr_schedule"] = True
    if args.lr_schedule_patience is not None:
        overrides["lr_schedule_patience"] = args.lr_schedule_patience
    if args.oversample:
        overrides["oversample"] = True
    if args.no_class_weights:
        overrides["class_weights"] = False
    if args.focal_gamma is not None:
        overrides["focal_gamma"] = args.focal_gamma
    if args.attention_heads is not None:
        overrides["attention_heads"] = args.attention_heads
    if args.hidden_dim is not None:
        overrides["hidden_dim"] = args.hidden_dim
    if args.embedding_dim is not None:
        overrides["embedding_dim"] = args.embedding_dim
    if args.dropout is not None:
        overrides["dropout"] = args.dropout
    if args.w_dept is not None:
        overrides["w_dept"] = args.w_dept
    if args.pretrained_embeddings:
        overrides["pretrained_embeddings"] = True

    train_model(
        model_type=args.model_type,
        multi_task=args.multi_task,
        optimizer_name=args.optimizer,
        lr=args.lr,
        epochs=args.epochs,
        overrides=overrides or None,
        suffix=args.suffix,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
