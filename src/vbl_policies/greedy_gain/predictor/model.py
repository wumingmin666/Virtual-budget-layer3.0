"""GreedyGain's frozen prompt representation and private success head."""

from __future__ import annotations

import torch
from torch import nn


def head(kind: str, width: int, classes: int, hidden_dim=128, dropout=0.1) -> nn.Module:
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, classes),
        )
    raise ValueError("unknown GreedyGain head")


@torch.inference_mode()
def forecast(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    logits = model.eval()(features.float())
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite GreedyGain logits")
    return logits.sigmoid()
