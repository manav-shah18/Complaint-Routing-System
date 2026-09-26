"""
PyTorch Dataset classes over the split artifacts produced by
nlp/training/prepare_data.py. Two variants because the FFNN and the
LSTM/GRU models consume genuinely different inputs (see
docs/word_embeddings.md for why both embedding strategies coexist).
"""

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from server.nlp.feature_engineering.features import FeatureEngineer
from server.nlp.labels import taxonomy


class ComplaintEmbeddingDataset(Dataset):
    """Feeds the FFNN baseline: precomputed 300-dim spaCy embedding -> labels."""

    def __init__(self, csv_path: str, embeddings_npy_path: str):
        self.df = pd.read_csv(csv_path)
        self.embeddings = np.load(embeddings_npy_path)
        assert len(self.df) == len(self.embeddings), (
            f"Row count mismatch between {csv_path} ({len(self.df)}) and "
            f"{embeddings_npy_path} ({len(self.embeddings)})"
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        embedding = torch.tensor(self.embeddings[idx], dtype=torch.float32)
        dept_label = taxonomy.department_to_index[row["department"]]
        urgency_label = taxonomy.urgency_to_index[row["urgency"]]
        return embedding, dept_label, urgency_label


def dynamic_pad_collate(batch):
    """
    Pads each batch to its own longest sequence instead of the global
    max_sequence_length (283). Most complaints are far shorter than that
    (median 68 tokens), so the fixed-width tensors were mostly padding.

    Correctness is unchanged - the models already use pack_padded_sequence
    with true lengths, so padded steps were never treated as real tokens.
    This only removes wasted computation.
    """
    sequences, lengths, dept_labels, urgency_labels = zip(*batch)
    longest = max(int(l) for l in lengths)
    trimmed = torch.stack([seq[:longest] for seq in sequences])
    return (
        trimmed,
        torch.stack(lengths),
        torch.tensor(dept_labels, dtype=torch.long),
        torch.tensor(urgency_labels, dtype=torch.long),
    )


class ComplaintSequenceDataset(Dataset):
    """Feeds the LSTM/GRU models: processed_text -> padded token-index sequence -> labels."""

    def __init__(self, csv_path: str, feature_engineer: FeatureEngineer):
        self.df = pd.read_csv(csv_path)
        self.fe = feature_engineer

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        tokens = str(row["processed_text"]).split()
        true_length = min(len(tokens), self.fe.max_sequence_length) or 1  # never 0, pack_padded_sequence requires length >= 1
        features = self.fe.prepare_features(tokens)

        sequence = torch.tensor(features["sequence"], dtype=torch.long)
        length = torch.tensor(true_length, dtype=torch.long)
        dept_label = taxonomy.department_to_index[row["department"]]
        urgency_label = taxonomy.urgency_to_index[row["urgency"]]
        return sequence, length, dept_label, urgency_label
