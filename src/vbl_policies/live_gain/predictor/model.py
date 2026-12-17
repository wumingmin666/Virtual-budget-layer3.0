"""One logit for stopping now, one for each relative future endpoint."""

from torch import nn


def head(width: int, windows: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(width, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, windows + 1),
    )
