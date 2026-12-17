"""One example per question. Select exclusively on validation gain error."""

import hashlib
import math
from copy import deepcopy

import torch
from safetensors.torch import save
from torch.nn.functional import binary_cross_entropy_with_logits

from ...common.hidden_cache import cached_features
from ..predictor.model import head
from ..protocol import FEATURE
from .labels import outcomes, transitions


def losses(logits, target):
    # Subtract endpoint errors. Index zero is supervised by BCE alone.
    errors = (logits.sigmoid() - target)[:, 1:]
    adjacent = errors.diff(dim=1).square().mean()
    i, j = torch.triu_indices(errors.shape[1], errors.shape[1], offset=2, device=errors.device)
    distant = (errors[:, j] - errors[:, i]).square().mean()
    return dict(
        bce=binary_cross_entropy_with_logits(logits, target),
        adjacent_mse=adjacent,
        long_mse=distant,
        delta_mse=(adjacent + distant) / 2,
    )


def diagnostics(pred, observed, interval):
    y = observed.mean(1)
    stats = {}
    for a, b in ((16, 32), (16, 64), (16, 128), (64, 128), (128, 192), (192, 256)):
        if a % interval or b % interval or b // interval >= y.shape[1]:
            continue
        i, j = a // interval, b // interval
        predicted = pred[:, j] - pred[:, i]
        actual = y[:, j] - y[:, i]
        groups = torch.tensor_split(predicted.argsort(descending=True, stable=True), 4)
        means = [float(actual[g].mean()) if len(g) else None for g in groups]
        stats[f"{a}-{b}"] = dict(
            predicted=float(predicted.mean()),
            observed=float(actual.mean()),
            std=float(predicted.std(unbiased=False)),
            bias=float((predicted - actual).mean()),
            mse=float((predicted - actual).square().mean()),
            sign_agreement=float((predicted.sign() == actual.sign()).float().mean()),
            quartiles=means,
            top_gain_lift=float(actual[groups[0]].mean() - actual.mean()),
            **transitions(observed, i, j),
        )
    return dict(
        intervals=stats,
        predicted=pred.mean(0).tolist(),
        observed=y.mean(0).tolist(),
        mae=(pred - y).abs().mean(0).tolist(),
    )


def train_head(seed, training, selection, params, network, weight):
    x, y = training
    vx, vy = selection
    torch.manual_seed(seed)
    net = head("mlp", x.shape[1], y.shape[1], **network)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    history = []
    best_score = (math.inf, math.inf)
    for epoch in range(1, params["epochs"] + 1):
        net.train()
        totals: dict[str, float] = {}
        for idx in torch.randperm(len(x)).split(params["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            parts = losses(net(x[idx]), y[idx])
            parts["total"] = parts["bce"] + weight * parts["delta_mse"]
            parts["total"].backward()
            optimizer.step()
            for k, v in parts.items():
                totals[k] = totals.get(k, 0) + float(v.detach()) * len(idx) / len(x)
        net.eval()
        with torch.no_grad():
            valid = {k: float(v) for k, v in losses(net(vx), vy).items()}
        if not all(math.isfinite(v) for v in [*valid.values(), *totals.values()]):
            raise ValueError("nonfinite GreedyGain loss")
        history.append(dict(epoch=epoch, train=totals, validation=valid))
        score = (valid["delta_mse"], valid["bce"])
        if score < best_score:
            best_score, best_epoch, best = score, epoch, deepcopy(net)
            best_metrics = valid
        elif epoch - best_epoch >= params["patience"]:
            break
    return best, dict(
        seed=seed,
        epoch=best_epoch,
        delta_weight=weight,
        history=history,
        **best_metrics,
    )


def fit_hidden(folder, records, meta, encoder, batch_size, features=None):
    if meta["method_id"] != "greedy_gain" or encoder.model_sha256 != meta["model_sha256"]:
        raise ValueError("wrong owner or base model")
    train, valid = records["train"], records["validation"]
    rows = train + valid
    ids = [r["sample_id"] for r in rows]
    select, replay = (set(meta["partition"][k]) for k in ("selection", "replay"))
    if (
        not train
        or len(ids) != len(set(ids))
        or not select
        or not replay
        or select & replay
        or select | replay != set(ids[len(train) :])
    ):
        raise ValueError("invalid GreedyGain split")
    observed = outcomes(rows, meta)
    y = observed.mean(1)
    x, cache = cached_features(features or folder, rows, meta, encoder, batch_size, FEATURE)
    idx = [i for i, sid in enumerate(ids) if sid in select]
    params = meta["fit"]["training"]
    network = meta["fit"]["network"]
    seeds = params["seeds"]
    weight = params["delta_weight"]
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not math.isfinite(weight)
        or weight < 0
        or min(params[k] for k in ("epochs", "patience", "batch_size")) < 1
    ):
        raise ValueError("invalid training parameters")
    report = dict(
        cache=cache.name,
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        selection_metric="delta_mse_then_bce",
        train_mean=y[: len(train)].mean(0).tolist(),
    )
    for name, w in [("main", weight)] + ([("bce_control", 0.0)] if weight else []):
        candidates = [
            train_head(
                seed, (x[: len(train)], y[: len(train)]), (x[idx], y[idx]), params, network, w
            )
            for seed in seeds
        ]
        net, stats = min(candidates, key=lambda pair: (pair[1]["delta_mse"], pair[1]["bce"]))
        weights = save(net.state_dict())
        sha = hashlib.sha256(weights).hexdigest()
        filename = f"{name}-{stats['seed']}-{sha[:12]}.safetensors"
        (folder / filename).write_bytes(weights)
        model = dict(
            schema=2,
            network=network,
            owner="greedy_gain",
            head="mlp",
            feature=FEATURE,
            weights=filename,
            sha256=sha,
            width=x.shape[1],
        )
        with torch.no_grad():
            metrics = diagnostics(net(x[idx]).sigmoid(), observed[idx], meta["interval"])
        report[name] = dict(selected=model, candidates=[s for _, s in candidates], metrics=metrics)
        if name == "main":
            meta["validation"] = dict(
                samples=len(idx),
                replay_samples=len(replay),
                **{k: v for k, v in stats.items() if k != "history"},
            )
    return report["main"]["selected"], report
