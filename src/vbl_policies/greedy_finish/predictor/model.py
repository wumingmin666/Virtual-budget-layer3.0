"""GreedyFinish's frozen prompt representation and private completion heads."""

from __future__ import annotations

import torch
from torch import nn


def head(kind: str, width: int, classes: int, hidden_dim=128, dropout=0.1) -> nn.Module:
    if kind == "linear":
        return nn.Linear(width, classes)
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(width, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, classes),
        )
    raise ValueError("unknown GreedyFinish head")


@torch.inference_mode()
def forecast(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    logits = model.eval()(features.float())
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite GreedyFinish logits")
    # Drop the censored class only AFTER normalization. Preserve the whole horizon.
    return logits.double().softmax(-1)[:, :-1].cumsum(-1).clamp_max(1)
