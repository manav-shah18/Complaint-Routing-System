"""
FFNN baseline: department classification from the precomputed 300-dim spaCy
embedding column (nlp/semantic/semantic_model.py). No word order, no
sequence handling — a bag-of-vectors input to a plain feedforward net. This
is deliberately the fastest thing to get training end-to-end correctly
before investing in LSTM/GRU (see docs/model_architecture.md).

Department-only by design: the multi-task (department + urgency) head is
added to whichever of LSTM/GRU wins the sequence-model comparison, not to
this baseline.
"""

import torch.nn as nn

from server.nlp.model_architecture.base import ModelOutput

EMBEDDING_DIM = 300
NUM_DEPARTMENTS = 8


class FFNNClassifier(nn.Module):
    def __init__(self, input_dim: int = EMBEDDING_DIM, num_departments: int = NUM_DEPARTMENTS, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_departments),
        )

    def forward(self, embeddings) -> ModelOutput:
        department_logits = self.net(embeddings)
        return ModelOutput(department_logits=department_logits)
