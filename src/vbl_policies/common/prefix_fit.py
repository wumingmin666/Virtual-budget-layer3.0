"""Independent CPU optimization runs with method-specific selection and tie-breaking."""

import hashlib
import math
from copy import deepcopy

import torch
from safetensors.torch import save


def select_head(target, data, meta, head, loss_fn, evaluate, *, criteria=("brier", "nll")):
    training, selection = data["train"], data["selection"]
    params = meta["fit"]["training"]
    network = meta["fit"]["network"]
    cap, step = meta["hard_cap"], meta["interval"]
    size = params["batch_size"]
    if (
        not params["seeds"]
        or len(set(params["seeds"])) != len(params["seeds"])
        or min(size, params["epochs"], params["patience"]) <= 0
    ):
        raise ValueError("invalid training seeds or iteration counts")
    width = training.states.shape[1]
    candidates = []
    best_key = (math.inf, math.inf)
    for seed in params["seeds"]:
        torch.manual_seed(seed)
        net = head(width, cap // step, **network)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
        )
        key = (math.inf, math.inf)
        best_epoch = 0
        for epoch in range(1, params["epochs"] + 1):
            net.train()
            for index in torch.randperm(len(training.states)).split(size):
                optimizer.zero_grad(set_to_none=True)
                logits = net(training.states[index].float())
                loss = loss_fn(logits, training, index, step)
                loss.backward()
                optimizer.step()
            net.eval()
            metrics = evaluate(net, selection, cap, step, size)
            score = (metrics[criteria[0]], metrics[criteria[1]])
            if not all(math.isfinite(v) for v in score):
                raise ValueError("nonfinite validation score")
            if score < key:
                key, best_epoch = score, epoch
                best = deepcopy(net)
            elif epoch - best_epoch >= params["patience"]:
                break
        record = dict(
            seed=seed, epoch=best_epoch, epochs=epoch, **dict(zip(criteria, key, strict=True))
        )
        candidates.append(record)
        if key < best_key:
            best_key, winner, chosen = key, best, record
    payload = save(winner.state_dict())
    weights = "head.safetensors"
    (target / weights).write_bytes(payload)
    return (
        winner,
        dict(
            width=width,
            network=network,
            weights=weights,
            sha256=hashlib.sha256(payload).hexdigest(),
        ),
        dict(
            candidates=candidates,
            selected=chosen,
            prefixes={k: len(v.states) for k, v in data.items()},
        ),
    )
