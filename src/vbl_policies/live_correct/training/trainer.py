"""Choose the private head by cumulative natural-correct Brier, then joint NLL."""

import math

import torch

from vbl.models import LAST_HIDDEN

from ...common.prefix_fit import select_head
from ..predictor.model import head, probabilities
from ..protocol import SCHEMA
from .labels import nll


def loss_fn(logits, data, index, step):
    return nll(
        logits, data.remaining[index], data.eos[index], data.valid[index], data.correct[index], step
    )


def binary_metrics(p, y):
    """Aggregate tied scores before computing ROC area and average precision."""
    y = y.float()
    n = len(y)
    pos = int(y.sum())
    report = dict(
        count=n,
        positive=pos,
        negative=n - pos,
        predicted=float(p.mean()) if n else None,
        brier=float((p - y).square().mean()) if n else None,
        auroc=None,
        average_precision=None,
    )
    if not 0 < pos < n:
        return report
    order = p.argsort(descending=True)
    ends = torch.unique_consecutive(p[order], return_counts=True)[1].cumsum(0)
    tp = y[order].cumsum(0)[ends - 1]
    fp = ends - tp
    zero = torch.zeros(1)
    report["auroc"] = float(
        torch.trapezoid(torch.cat((zero, tp / pos)), torch.cat((zero, fp / (n - pos))))
    )
    report["average_precision"] = float((tp.diff(prepend=zero) * tp / ends).sum() / pos)
    return report


def counts(data):
    initial = data.age == 0

    def totals(mask):
        return dict(
            total=int(mask.sum()),
            eos=int((mask & data.eos).sum()),
            valid=int((mask & data.valid).sum()),
            correct=int((mask & data.correct).sum()),
            wrong=int((mask & data.valid & ~data.correct).sum()),
        )

    return dict(trajectories=totals(initial), prefixes=totals(torch.ones_like(initial)))


@torch.inference_mode()
def evaluate(net, data, cap, step, batch_size, *, prior=None, training=None):
    net.eval()
    logits = torch.cat([net(chunk.float()) for chunk in data.states.split(batch_size)])
    q, v, c, valid_cdf, p = probabilities(logits)
    h = torch.arange(step, cap + 1, step)
    visible = data.age[:, None] + h <= cap
    within = data.remaining[:, None] <= h
    target = (data.correct[:, None] & within).float()

    def brier(curve):
        return float((((curve - target).square() * visible).sum(1) / visible.sum(1)).mean())

    joint = float(loss_fn(logits, data, slice(None), step))
    score = brier(p)
    if not math.isfinite(score) or not math.isfinite(joint):
        raise ValueError("nonfinite LiveCorrect validation metrics")
    metrics = {"brier": score, "nll": joint}
    if training is None:
        return metrics
    risk = h - step < data.remaining[:, None]
    events = risk & within & data.eos[:, None]
    groups = []
    baseline = torch.zeros_like(p)
    complete = True
    for age in data.age.unique().tolist():
        mask = data.age == age
        train_mask = training.age == age
        available = training.remaining[train_mask, None]
        successful = training.correct[train_mask, None]
        if len(available):
            baseline[mask] = (successful & (available <= h)).float().mean(0)
        else:
            complete = False
        for j, horizon in enumerate(h.tolist()):
            if age + horizon <= cap:
                a, b = p[mask, j], target[mask, j]
                groups.append(
                    dict(
                        age=age,
                        horizon=horizon,
                        count=len(a),
                        predicted=float(a.mean()),
                        observed=float(b.mean()),
                        brier=float((a - b).square().mean()),
                    )
                )
    metrics.update(
        by_age_horizon=groups,
        eos=binary_metrics(q[risk], events[risk]),
        validity=binary_metrics(v[events], data.valid[data.eos]),
        correctness=binary_metrics(c[data.valid, 0], data.correct[data.valid]),
        cumulative=binary_metrics(p[visible], target[visible]),
        controls=dict(
            age_brier=brier(baseline) if complete else None,
            constant_correctness=prior,
            constant_correctness_brier=brier(valid_cdf * prior) if prior is not None else None,
        ),
    )
    return metrics


def train(target, data, meta):
    winner, weights, report = select_head(target, data, meta, head, loss_fn, evaluate)
    summary = {k: counts(v) for k, v in data.items()}
    stat = summary["train"]["trajectories"]
    prior = stat["correct"] / stat["valid"] if stat["valid"] else None
    report["supervision"] = summary
    report["calibration"] = evaluate(
        winner,
        data["selection"],
        meta["hard_cap"],
        meta["interval"],
        meta["fit"]["training"]["batch_size"],
        prior=prior,
        training=data["train"],
    )
    return dict(owner="live_correct", schema=SCHEMA, feature=LAST_HIDDEN, **weights), report
