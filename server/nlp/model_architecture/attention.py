"""
Additive (Bahdanau-style) attention over a sequence of encoder outputs.

Shared by the LSTM and GRU classifiers rather than duplicated in each — both
need the same "which timesteps mattered" pooling step. Chosen as the
interpretability signal for the UI's "how the model decided" panel because
it's cheap and naturally per-token; raw LSTM/GRU gate activations are not
exposed by PyTorch's cuDNN-backed nn.LSTM/nn.GRU without abandoning the
fused kernel for a manual per-step loop, which isn't worth it for what the
UI needs (see docs/model_architecture.md Key Decisions).
"""

import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, encoder_outputs: torch.Tensor, mask: torch.Tensor) -> tuple:
        """
        encoder_outputs: (B, T, hidden_dim)
        mask: (B, T) boolean, True where a timestep is real (not padding)

        Returns (context: (B, hidden_dim), attn_weights: (B, T))
        """
        scores = self.score(encoder_outputs).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=1)  # (B, T)

        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)  # (B, hidden_dim)
        return context, attn_weights


class MultiHeadAdditiveAttention(nn.Module):
    """
    Several additive attention heads over the same encoder outputs, summed.

    Each head learns its own scoring vector, so different heads can latch on
    to different evidence (one on the product word, another on the complaint
    verb). The per-token weights reported to the UI are the mean across
    heads, so the explanation panel keeps working unchanged.

    Whether this actually beats single-head attention on this task is an
    empirical question - see docs/model_architecture.md for the measured
    result rather than an assumption.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.score = nn.Linear(hidden_dim, num_heads)

    def forward(self, encoder_outputs: torch.Tensor, mask: torch.Tensor) -> tuple:
        scores = self.score(encoder_outputs)                      # (B, T, H)
        scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        attn = torch.softmax(scores, dim=1)                       # (B, T, H)

        # (B, H, T) x (B, T, D) -> (B, H, D), then average the heads.
        context = torch.bmm(attn.transpose(1, 2), encoder_outputs).mean(dim=1)
        return context, attn.mean(dim=-1)
