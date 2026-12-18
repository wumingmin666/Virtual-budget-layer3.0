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


def train_head(kind, seed, training, selection, params, network):
    x, y = training
    vx, vy = selection
    torch.manual_seed(seed)
    net = head(kind, x.shape[1], y.shape[1], **network)
    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=params.get("learning_rate", 3e-4),
        weight_decay=params.get("weight_decay", 0.01),
    )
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
        if not math.isfinite(nll):
            raise ValueError("nonfinite GreedyFinish validation loss")
        if nll < best_loss:
            best_loss, best_epoch = nll, epoch
            best = deepcopy(net)
        elif epoch - best_epoch >= params.get("patience", 5):
            break

    prediction = forecast(best, vx)
    actual = vy.double().cumsum(1)[:, :-1]
    # Expected squared error against each binary trajectory, not its soft mean.
    brier = (actual * (1 - prediction).square() + (1 - actual) * prediction.square()).mean(0)
    metrics = dict(
        seed=seed,
        head=kind,
        epoch=best_epoch,
        epochs=epoch,
        nll=best_loss,
        brier=float(brier.mean()),
        brier_by_endpoint=brier.tolist(),
        mean_cdf=prediction.mean(0).tolist(),
        observed_cdf=actual.mean(0).tolist(),
    )
    return best, metrics


def fit_tensors(folder, x, y, cache, meta):
    """Only training and selection tensors enter the optimizer and model selection."""
    n = meta["train_count"]
    training = x[:n], y[:n]
    validation = x[n:], y[n:]
    if len(x) != n + len(meta["partition"]["selection"]) or len(y) != len(x):
        raise ValueError("invalid training/selection counts")
    results = []
    best = {}
    spec = meta.get("fit", {})
    params = spec.get("training", {})
    network = spec.get("network", {})
    seeds = params.get("seeds", [0, 1, 2])
    if not seeds or len(set(seeds)) != len(seeds) or params.get("epochs", 50) < 1:
        raise ValueError("invalid training seeds or epochs")
    for kind in ("mlp", "linear"):
        for seed in seeds:
            net, stats = train_head(kind, seed, training, validation, params, network)
            weights = save(net.state_dict())
            sha = hashlib.sha256(weights).hexdigest()
            filename = f"{kind}-{seed}-{sha[:12]}.safetensors"
            (folder / filename).write_bytes(weights)
            model = dict(
                schema=2,
                network=network,
                owner="greedy_finish",
                head=kind,
                feature=FEATURE,
                weights=filename,
                sha256=sha,
                width=x.shape[1],
            )
            results.append(dict(model=model, metrics=stats))
        best[kind] = min(results[-len(seeds) :], key=lambda r: r["metrics"]["nll"])
    report = dict(
        cache=cache.name,
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        candidates=results,
        selected={k: v["model"] for k, v in best.items()},
        prior=training[1].double().mean(0).cumsum(0)[:-1].clamp_max(1).tolist(),
    )
    meta["validation"] = dict(
        samples=len(x) - n,
        replay_samples=len(meta["partition"]["replay"]),
        **best["mlp"]["metrics"],
    )
    return best["mlp"]["model"], report
