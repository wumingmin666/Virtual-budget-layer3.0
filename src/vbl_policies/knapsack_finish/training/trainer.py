"""Per-question soft targets, private feature cache and held-out model selection."""

from __future__ import annotations

import hashlib
import math
from copy import deepcopy

import torch
from safetensors.torch import save
from torch.nn.functional import cross_entropy

from ..predictor.model import forecast, head
from ..protocol import FEATURE


def conditional_metrics(predicted, observed, interval, draws):
    """Brier on surviving trajectories, weighted by survivors per question."""
    result = []
    windows = predicted.shape[1]
    for age in sorted({max(1, windows * q // 4) * interval for q in range(1, 4)}):
        for extra in sorted({interval, 2 * interval, 4 * interval, windows * interval - age}):
            if age % interval or extra % interval or age + extra > interval * predicted.shape[1]:
                continue
            i, j = age // interval - 1, (age + extra) // interval - 1
            survivors = ((1 - observed[:, i]) * draws).round()
            hits = ((observed[:, j] - observed[:, i]) * draws).round()
            denominator = 1 - predicted[:, i]
            valid = denominator > 1e-8
            probability = (predicted[:, j] - predicted[:, i]) / denominator.clamp_min(1e-8)
            errors = hits * (1 - probability).square() + (survivors - hits) * probability.square()
            n = int(survivors[valid].sum())
            result.append(
                dict(
                    age=age,
                    extra=extra,
                    survivors=int(survivors.sum()),
                    evaluated=n,
                    brier=float(errors[valid].sum() / n) if n else None,
                )
            )
    return result


def train_head(seed, training, selection, params, network):
    x, y = training
    vx, vy = selection
    torch.manual_seed(seed)
    net = head("mlp", x.shape[1], y.shape[1], **network)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=params.get("learning_rate", 3e-4),
        weight_decay=params.get("weight_decay", 0.01),
    )
    actual = vy.double().cumsum(1)[:, :-1].clamp_max(1)
    best_loss, best_epoch = math.inf, 0
    for epoch in range(1, params.get("epochs", 50) + 1):
        net.train()
        for idx in torch.randperm(len(x)).split(params.get("batch_size", 128)):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            nll = float(cross_entropy(net(vx), vy))
        prediction = forecast(net, vx)
        # Average squared error of binary EOS outcomes, not squared error of soft means.
        brier = (actual * (1 - prediction).square() + (1 - actual) * prediction.square()).mean(0)
        score = float(brier.mean())
        if not math.isfinite(nll) or not math.isfinite(score):
            raise ValueError("nonfinite KnapsackFinish validation loss")
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best = deepcopy(net)
            metrics = dict(
                seed=seed,
                head="mlp",
                epoch=epoch,
                nll=nll,
                brier=score,
                brier_by_endpoint=brier.tolist(),
                mean_cdf=prediction.mean(0).tolist(),
                observed_cdf=actual.mean(0).tolist(),
            )
        elif epoch - best_epoch >= params.get("patience", 5):
            break
    metrics["epochs"] = epoch
    return best, metrics


def fit_tensors(folder, x, y, cache, meta):
    n = meta["train_count"]
    if (
        meta["method_id"] != "knapsack_finish"
        or len(x) != n + len(meta["partition"]["selection"])
        or len(y) != len(x)
    ):
        raise ValueError("invalid KnapsackFinish owner or partition")
    training = x[:n], y[:n]
    validation = x[n:], y[n:]
    results = []
    best = None
    spec = meta.get("fit", {})
    params = spec.get("training", {})
    network = spec.get("network", {})
    seeds = params.get("seeds", [0, 1, 2])
    if not seeds or len(set(seeds)) != len(seeds) or params.get("epochs", 50) < 1:
        raise ValueError("invalid training seeds or epochs")
    for seed in seeds:
        net, stats = train_head(seed, training, validation, params, network)
        results.append(stats)
        if best is None or stats["brier"] < best[1]["brier"]:
            best = net, stats
    assert best is not None
    winner, metrics = best
    weights = save(winner.state_dict())
    sha = hashlib.sha256(weights).hexdigest()
    filename = f"mlp-{metrics['seed']}-{sha[:12]}.safetensors"
    (folder / filename).write_bytes(weights)
    model = dict(
        schema=2,
        network=network,
        owner="knapsack_finish",
        head="mlp",
        feature=FEATURE,
        weights=filename,
        sha256=sha,
        width=x.shape[1],
    )
    report = dict(
        cache=cache.name,
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        selection_metric="brier",
        candidates=results,
        selected=model,
        conditional=conditional_metrics(
            forecast(winner, validation[0]),
            validation[1].double().cumsum(1)[:, :-1],
            meta["interval"],
            meta["samples_per_question"],
        ),
    )
    meta["validation"] = dict(
        samples=len(x) - n, replay_samples=len(meta["partition"]["replay"]), **metrics
    )
    return model, report
