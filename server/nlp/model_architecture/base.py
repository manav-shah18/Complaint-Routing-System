"""
Shared output contract and shared sequence-encoder trunk for every routing
model (FFNN/LSTM/GRU).

Training, evaluation, and routing_logic code all consume ModelOutput rather
than each model's raw return value, so swapping architectures never requires
touching the surrounding pipeline code.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Type

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from server.nlp.model_architecture.attention import AdditiveAttention, MultiHeadAdditiveAttention


@dataclass
class ModelOutput:
    department_logits: Tensor
    urgency_logits: Optional[Tensor] = None
    extra: Dict[str, Tensor] = field(default_factory=dict)


class RecurrentClassifier(nn.Module):
    """
    Shared trunk for the LSTM and GRU classifiers: trainable embedding ->
    bidirectional RNN -> additive attention -> department head (+ optional
    urgency head). `nlp/model_architecture/lstm_model.py` and `gru_model.py`
    are thin subclasses that only fix `rnn_cls`, so the encoder/attention/head
    logic exists exactly once (mirrors the reuse-not-duplicate convention
    used throughout nlp/, e.g. nlp/ner/text_prep.py composing preprocessing
    functions instead of reimplementing them).

    Bidirectional is used because both directions of a complaint narrative
    carry meaning (e.g. an early "not" negating a later clause) — this also
    matches the "BiLSTM/BiGRU" the NLP handoff docstring already anticipated
    (nlp/semantic/semantic_model.py).

    Sequences are packed with pack_padded_sequence using true lengths so the
    RNN never processes padding timesteps as if they were real tokens (a
    correctness step, independent of the project's separate decision to use
    static rather than dynamic per-batch padding — see
    docs/training_and_optimization.md).
    """

    def __init__(
        self,
        rnn_cls: Type[nn.Module],
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_departments: int = 8,
        num_urgency_levels: int = 3,
        multi_task: bool = False,
        dropout: float = 0.3,
        padding_idx: int = 0,
        attention_heads: int = 1,
        pretrained_embeddings=None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        if pretrained_embeddings is not None:
            # Seed with pretrained vectors but leave the layer trainable - the
            # model can still move any vector it disagrees with.
            with torch.no_grad():
                self.embedding.weight.copy_(torch.as_tensor(pretrained_embeddings))
                self.embedding.weight[padding_idx].zero_()
        self.rnn = rnn_cls(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attention = (
            AdditiveAttention(hidden_dim * 2)
            if attention_heads <= 1
            else MultiHeadAdditiveAttention(hidden_dim * 2, num_heads=attention_heads)
        )
        self.dropout = nn.Dropout(dropout)
        self.department_head = nn.Linear(hidden_dim * 2, num_departments)
        self.urgency_head = nn.Linear(hidden_dim * 2, num_urgency_levels) if multi_task else None

    def forward(self, sequences: Tensor, lengths: Tensor) -> ModelOutput:
        """
        sequences: (B, T) padded token-index tensor (0 = PAD)
        lengths: (B,) true (unpadded) token count per sequence
        """
        mask = sequences != 0  # (B, T)

        embedded = self.embedding(sequences)  # (B, T, embedding_dim)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.rnn(packed)
        rnn_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=sequences.size(1))

        context, attn_weights = self.attention(rnn_out, mask)
        context = self.dropout(context)

        department_logits = self.department_head(context)
        urgency_logits = self.urgency_head(context) if self.urgency_head is not None else None

        return ModelOutput(
            department_logits=department_logits,
            urgency_logits=urgency_logits,
            extra={"attention_weights": attn_weights},
        )
