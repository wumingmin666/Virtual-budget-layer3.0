"""Align absolute endpoint observations to each open, committed prefix."""

from dataclasses import dataclass

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from ...common.endpoints import outcomes
from ...common.prefix_states import Prefixes


@dataclass
class LabeledPrefixes(Prefixes):
    targets: torch.Tensor


def annotate(prefixes, rows, meta):
    absolute = outcomes(rows, meta).flatten(0, 1)
    step = meta["interval"]
    draws = [draw for row in rows for draw in row["draws"]]
    lengths = torch.tensor([d["length"] for d in draws])
    eos = torch.tensor([d["eos"] for d in draws])
    grid = torch.arange(absolute.shape[1])
    source, start = torch.where(grid[None, :] * step < lengths[:, None])
    if (
        not torch.equal(prefixes.age, start * step)
        or not torch.equal(prefixes.remaining, lengths[source] - prefixes.age)
        or not torch.equal(prefixes.eos, eos[source])
        or len(prefixes.states) != len(source)
    ):
        raise ValueError("misaligned LiveGain prefixes")
    # EOS is absorbing. Only the trained cap censors the relative endpoint grid.
    index = start[:, None] + grid
    targets = absolute[source[:, None], index.clamp_max(len(grid) - 1)]
    targets[index >= len(grid)] = -1
    return LabeledPrefixes(**vars(prefixes), targets=targets)


def masked_mean(values, mask):
    return (values * mask).sum(1) / mask.sum(1).clamp_min(1)


def gain_terms(probabilities, targets):
    visible = targets[:, 1:] >= 0
    error = probabilities - targets
    paired = (error[:, 1:] - error[:, :1]).square()
    short = paired[:, 0]
    long = masked_mean(paired[:, 1:], visible[:, 1:])
    has_long = visible[:, 1:].any(1)
    return torch.where(has_long, (short + long) / 2, short), short, long, has_long


def losses(logits, targets):
    # Normalize within each prefix before averaging. Even a final open prefix
    # has both the stop option and one reachable future endpoint.
    bce = binary_cross_entropy_with_logits(logits, targets.clamp_min(0), reduction="none")
    future = masked_mean(bce[:, 1:], targets[:, 1:] >= 0)
    paired = gain_terms(logits.sigmoid(), targets)[0]
    return ((bce[:, 0] + future) / 2).mean(), paired.mean()
