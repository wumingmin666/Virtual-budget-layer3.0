"""EOS hazards, validity conditional on EOS, and one shared conditional correctness."""

import torch
from torch import nn


def head(width: int, windows: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 2 * windows + 1),
    )


def split(logits: torch.Tensor):
    n = logits.shape[-1] // 2
    if n == 0 or logits.shape[-1] != 2 * n + 1:
        raise ValueError("expected two window grids and a correctness logit")
    return logits[..., :n], logits[..., n : 2 * n], logits[..., -1:]


def probabilities(logits: torch.Tensor):
    q, v, c = split(logits.sigmoid())
    # Survival depends on every EOS, including invalid or incorrect answers.
    survival = torch.cat((torch.ones_like(c), (1 - q[..., :-1]).cumprod(-1)), dim=-1)
    valid = (survival * q * v).cumsum(-1).clamp(max=1)
    return q, v, c, valid, valid * c
