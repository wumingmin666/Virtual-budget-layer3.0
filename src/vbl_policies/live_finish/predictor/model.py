"""One conditional EOS logit per future interval."""

import torch
from torch import nn


def head(width: int, windows: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, windows),
    )


def cdf(logits: torch.Tensor) -> torch.Tensor:
    # Sum log survival so small early hazards are not lost to 1 - sigmoid rounding.
    return -torch.expm1(nn.functional.logsigmoid(-logits).cumsum(dim=-1))
