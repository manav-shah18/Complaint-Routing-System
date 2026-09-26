"""
Loss functions for the routing models.

MultiTaskLoss combines department and urgency cross-entropy for the
multi-task LSTM/GRU retrofit. Department is weighted higher (0.7 vs 0.3) by
default: it's the primary routing objective, has more classes (8 vs 3) to
discriminate, and urgency is a heuristic proxy label rather than verified
ground truth (nlp/labels/taxonomy.py) — it shouldn't dominate gradients for
a label we're not fully confident in. Both weights are constructor args, not
hardcoded, so they can be tuned; the values actually used get logged in
docs/training_and_optimization.md.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        department_class_weights: Optional[torch.Tensor] = None,
        urgency_class_weights: Optional[torch.Tensor] = None,
        w_dept: float = 0.7,
        w_urgency: float = 0.3,
        focal_gamma: float = 0.0,
    ):
        super().__init__()
        if focal_gamma and focal_gamma > 0:
            self.department_loss = FocalLoss(weight=department_class_weights, gamma=focal_gamma)
        else:
            self.department_loss = nn.CrossEntropyLoss(weight=department_class_weights)
        self.urgency_loss = nn.CrossEntropyLoss(weight=urgency_class_weights)
        self.w_dept = w_dept
        self.w_urgency = w_urgency

    def forward(self, department_logits, urgency_logits, dept_labels, urgency_labels):
        dept_loss = self.department_loss(department_logits, dept_labels)

        if urgency_logits is None:
            return dept_loss, {"department_loss": dept_loss.item(), "urgency_loss": None}

        urgency_loss = self.urgency_loss(urgency_logits, urgency_labels)
        total = self.w_dept * dept_loss + self.w_urgency * urgency_loss
        return total, {"department_loss": dept_loss.item(), "urgency_loss": urgency_loss.item()}


class FocalLoss(nn.Module):
    """
    Cross-entropy that down-weights already-easy examples by (1 - p)^gamma,
    so training keeps pushing on the classes it still gets wrong.

    Added to attack the smallest department (Money Transfers & Digital
    Services, 1.2% of rows), where inverse-frequency class weighting alone
    left recall poor. Class weights are still applied on top.

    gamma=0 reduces exactly to weighted cross-entropy, which makes this a
    clean A/B against the existing setup.
    """

    def __init__(self, weight: torch.Tensor = None, gamma: float = 2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt

        if self.weight is not None:
            loss = loss * self.weight[targets]
            return loss.sum() / self.weight[targets].sum()
        return loss.mean()
