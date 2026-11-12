"""
Loads a trained checkpoint (from server.nlp/training/train.py) and evaluates it on
the held-out test split — never touched until this step. Reports department
accuracy/macro-F1/classification report/confusion matrix, and urgency
accuracy/F1 for multi-task checkpoints.

Macro-F1 is the primary metric, not accuracy, because of the ~19:1
department class imbalance (docs/shared_decisions.md) — accuracy alone
would reward a model that just predicts "Debt Collection" most of the time.

Usage:
    python -m server.nlp.evaluation.evaluate --model_type ffnn
    python -m server.nlp.evaluation.evaluate --model_type lstm
    python -m server.nlp.evaluation.evaluate --model_type gru --multi_task
    python -m server.nlp.evaluation.evaluate --compare ffnn lstm gru gru_multitask
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless — this script writes PNGs, never shows a window
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy
from server.nlp.model_architecture.ffnn_model import FFNNClassifier
from server.nlp.model_architecture.gru_model import GRUClassifier
from server.nlp.model_architecture.lstm_model import LSTMClassifier
from server.nlp.training.datasets import ComplaintEmbeddingDataset, ComplaintSequenceDataset

SAVED_MODELS_DIR = "server/nlp/saved_models"
REPORTS_DIR = "server/nlp/evaluation/reports"
TEST_CSV = "datasets/test/complaints_test.csv"
TEST_EMBEDDINGS = "datasets/test/embeddings_test.npy"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(run_name: str, device: torch.device):
    checkpoint = torch.load(os.path.join(SAVED_MODELS_DIR, f"{run_name}_best.pt"), map_location=device)
    model_type = checkpoint["model_type"]
    model_cfg = checkpoint["model_cfg"]
    multi_task = checkpoint["multi_task"]

    if model_type == "ffnn":
        model = FFNNClassifier(dropout=model_cfg["dropout"])
    else:
        vocab_size = len(FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json")).vocab)
        cls = LSTMClassifier if model_type == "lstm" else GRUClassifier
        model = cls(
            vocab_size=vocab_size,
            embedding_dim=model_cfg["embedding_dim"],
            hidden_dim=model_cfg["hidden_dim"],
            multi_task=multi_task,
            dropout=model_cfg["dropout"],
        )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, model_type, multi_task


def build_test_loader(model_type: str, batch_size: int = 256):
    if model_type == "ffnn":
        ds = ComplaintEmbeddingDataset(TEST_CSV, TEST_EMBEDDINGS)
    else:
        fe = FeatureEngineer.load_vocab(os.path.join(SAVED_MODELS_DIR, "vocab.json"))
        ds = ComplaintSequenceDataset(TEST_CSV, fe)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def run_inference(model, loader, device, model_type: str):
    dept_preds, dept_labels = [], []
    urgency_preds, urgency_labels = [], []

    with torch.no_grad():
        for batch in loader:
            if model_type == "ffnn":
                embeddings, d_labels, u_labels = batch
                output = model(embeddings.to(device))
            else:
                sequences, lengths, d_labels, u_labels = batch
                output = model(sequences.to(device), lengths.to(device))

            dept_preds.extend(output.department_logits.argmax(dim=1).cpu().tolist())
            dept_labels.extend(d_labels.tolist())
            if output.urgency_logits is not None:
                urgency_preds.extend(output.urgency_logits.argmax(dim=1).cpu().tolist())
                urgency_labels.extend(u_labels.tolist())

    return dept_preds, dept_labels, urgency_preds, urgency_labels


def evaluate_run(run_name: str) -> dict:
    device = get_device()
    model, model_type, multi_task = load_checkpoint(run_name, device)
    loader = build_test_loader(model_type)
    dept_preds, dept_labels, urgency_preds, urgency_labels = run_inference(model, loader, device, model_type)

    os.makedirs(REPORTS_DIR, exist_ok=True)

    dept_report = classification_report(
        dept_labels, dept_preds, target_names=taxonomy.DEPARTMENTS, zero_division=0
    )
    dept_acc = accuracy_score(dept_labels, dept_preds)
    dept_macro_f1 = f1_score(dept_labels, dept_preds, average="macro", zero_division=0)

    report_lines = [
        f"=== {run_name} - Department classification report (test split) ===",
        f"Accuracy: {dept_acc:.4f}  Macro-F1: {dept_macro_f1:.4f}",
        "",
        dept_report,
    ]

    cm = confusion_matrix(dept_labels, dept_preds)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(taxonomy.DEPARTMENTS)))
    ax.set_yticks(range(len(taxonomy.DEPARTMENTS)))
    ax.set_xticklabels(taxonomy.DEPARTMENTS, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(taxonomy.DEPARTMENTS, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{run_name} - department confusion matrix (test split)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    fig.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, f"{run_name}_confusion_matrix.png")
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)

    result = {
        "run_name": run_name,
        "model_type": model_type,
        "multi_task": multi_task,
        "dept_accuracy": dept_acc,
        "dept_macro_f1": dept_macro_f1,
    }

    if urgency_preds:
        urgency_acc = accuracy_score(urgency_labels, urgency_preds)
        urgency_macro_f1 = f1_score(urgency_labels, urgency_preds, average="macro", zero_division=0)
        urgency_report = classification_report(
            urgency_labels, urgency_preds, target_names=taxonomy.URGENCY_LEVELS, zero_division=0
        )
        report_lines += [
            "",
            f"=== {run_name} - Urgency classification report (test split, heuristic-label target) ===",
            f"Accuracy: {urgency_acc:.4f}  Macro-F1: {urgency_macro_f1:.4f}",
            "NOTE: urgency labels are a heuristic proxy (nlp/labels/taxonomy.py), not verified ground truth.",
            "These numbers measure self-consistency with that heuristic, not real-world urgency accuracy.",
            "",
            urgency_report,
        ]
        result["urgency_accuracy"] = urgency_acc
        result["urgency_macro_f1"] = urgency_macro_f1

    report_path = os.path.join(REPORTS_DIR, f"{run_name}_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n".join(report_lines))
    print(f"\nConfusion matrix saved to {cm_path}")
    print(f"Report saved to {report_path}")

    return result


def compare_runs(run_names: list):
    results = [evaluate_run(name) for name in run_names]
    print("\n=== Cross-model comparison (test split) ===")
    header = f"{'run':30s} {'dept_acc':>10s} {'dept_macroF1':>13s} {'urgency_acc':>12s} {'urgency_macroF1':>16s}"
    print(header)
    for r in results:
        print(
            f"{r['run_name']:30s} {r['dept_accuracy']:>10.4f} {r['dept_macro_f1']:>13.4f} "
            f"{r.get('urgency_accuracy', float('nan')):>12.4f} {r.get('urgency_macro_f1', float('nan')):>16.4f}"
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["ffnn", "lstm", "gru"], default=None)
    parser.add_argument("--multi_task", action="store_true")
    parser.add_argument("--compare", nargs="+", default=None, help="Run names (checkpoint prefixes) to compare, e.g. ffnn lstm gru gru_multitask")
    args = parser.parse_args()

    if args.compare:
        compare_runs(args.compare)
    elif args.model_type:
        run_name = f"{args.model_type}_multitask" if args.multi_task else args.model_type
        evaluate_run(run_name)
    else:
        parser.error("Provide --model_type or --compare")


if __name__ == "__main__":
    main()
