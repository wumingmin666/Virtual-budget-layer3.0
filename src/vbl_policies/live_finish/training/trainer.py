"""Fit prefix-weighted discrete survival likelihood and select by cumulative calibration."""

from __future__ import annotations

import math

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from vbl.models import LAST_HIDDEN

from ..predictor.model import cdf, head


def nll(logits, remaining, eos, step):
    """The event window contributes once. A cap without EOS is right censored."""
    starts = torch.arange(logits.shape[1], device=logits.device) * step
    at_risk = starts < remaining[:, None]
    events = at_risk & eos[:, None] & (remaining[:, None] <= starts + step)
    loss = binary_cross_entropy_with_logits(logits, events.float(), reduction="none")
    return (loss * at_risk).sum(dim=1).mean()


@torch.inference_mode()
def evaluate(net, data, cap, step, batch_size, *, details=False):
    net.eval()
    logits = torch.cat([net(chunk.float()) for chunk in data.states.split(batch_size)])
    predicted = cdf(logits)
    horizons = torch.arange(step, cap + 1, step)
    visible = horizons[None, :] + data.age[:, None] <= cap
    actual = (data.eos[:, None] & (data.remaining[:, None] <= horizons[None, :])).float()
    errors = (predicted - actual).square()
    scores = (errors * visible).sum(dim=1) / visible.sum(dim=1)
    metrics = dict(
        brier=scores.mean().item(), nll=nll(logits, data.remaining, data.eos, step).item()
    )
    if not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError("nonfinite LiveFinish validation metrics")
    if details:
        groups = []
        for age in data.age.unique().tolist():
            mask = data.age == age
            for j, h in enumerate(horizons.tolist()):
                if age + h <= cap:
                    groups.append(
                        dict(
                            age=age,
                            horizon=h,
                            count=int(mask.sum()),
                            predicted=float(predicted[mask, j].mean()),
                            observed=float(actual[mask, j].mean()),
                            brier=float(errors[mask, j].mean()),
                        )
                    )
        metrics["by_age_horizon"] = groups
    return metrics


def train(target, data, meta):
    from ...common.prefix_fit import select_head

    def loss_fn(logits, training, index, step):
        return nll(logits, training.remaining[index], training.eos[index], step)

    winner, weights, report = select_head(target, data, meta, head, loss_fn, evaluate)
    spec = dict(owner="live_finish", schema="survival_v1", feature=LAST_HIDDEN, **weights)
    report["calibration"] = evaluate(
        winner,
        data["selection"],
        meta["hard_cap"],
        meta["interval"],
        meta["fit"]["training"]["batch_size"],
        details=True,
    )
    return spec, report
