"""Only observed EOS supplies format supervision. Correctness requires a valid answer."""

from dataclasses import dataclass

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from ...common.prefix_states import Prefixes
from ..predictor.model import split


@dataclass
class LabeledPrefixes(Prefixes):
    valid: torch.Tensor
    correct: torch.Tensor


def annotate(prefixes, rows, step):
    draws = [draw for row in rows for draw in row["draws"]]
    for d in draws:
        eos, valid, correct = d["eos"], d["natural_valid"], d["natural_correct"]
        if (
            (not eos and (valid is not None or correct is not None))
            or (eos and type(valid) is not bool)
            or (valid and type(correct) is not bool)
            or (not valid and correct is not None)
        ):
            raise ValueError("inconsistent natural answer labels")
    # Match trajectory-major order, excluding the terminal position.
    counts = torch.tensor([(d["length"] + step - 1) // step for d in draws])
    source = torch.arange(len(draws)).repeat_interleave(counts)
    if not torch.equal(prefixes.eos, torch.tensor([d["eos"] for d in draws])[source]):
        raise ValueError("trajectory / prefix label mismatch")
    valid_t = torch.tensor([d["natural_valid"] is True for d in draws])[source]
    correct_t = torch.tensor([d["natural_correct"] is True for d in draws])[source]
    return LabeledPrefixes(**vars(prefixes), valid=valid_t, correct=correct_t)


def nll(logits, remaining, eos, valid, correct, step):
    q, v, c = split(logits)
    starts = torch.arange(q.shape[-1], device=q.device) * step
    risk = starts < remaining[:, None]
    event = risk & eos[:, None] & (remaining[:, None] <= starts + step)
    loss = (bce(q, event.float(), reduction="none") * risk).sum()
    loss += bce(v[event], valid[eos].float(), reduction="sum")
    observed = eos & valid
    loss += bce(c[observed, 0], correct[observed].float(), reduction="sum")
    return loss / len(remaining)
