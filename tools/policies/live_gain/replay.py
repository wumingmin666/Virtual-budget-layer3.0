"""Compare frozen allocations on the held-out trajectories. No online dependencies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load

from vbl_experiments.manifest import digest, fingerprint, model_files, read
from vbl_policies.common.optimization import knapsack, rank_plan
from vbl_policies.common.prefix_states import extract_groups
from vbl_policies.live_gain import LiveGainPredictor
from vbl_policies.live_gain.training.labels import annotate


def simulate(draws, forecasts, cap, step, rate, capacity, quantum, mode="rolling"):
    """Read a prefix only when reached. Score the final allocation once per question."""
    if (
        min(rate, capacity, quantum, step) <= 0
        or quantum % step
        or cap % step
        or rate > cap
        or mode not in {"fixed", "initial", "rolling", "first_window"}
        or (mode == "first_window" and rate < step)
        or (mode == "fixed" and rate % step)
    ):
        raise ValueError("invalid replay mode or grid")
    n = len(draws)
    free = n * rate
    age = [0] * n
    result = Counter(
        questions=n,
        correct=0,
        spent=0,
        zero=0,
        eos=0,
        forced=0,
        answer_tokens=0,
        rounds=0,
        improved=0,
        harmed=0,
        paused=0,
        abandoned=0,
        long_plans=0,
    )
    waiting = set()
    plans = []

    def advance(i, amount):
        nonlocal free
        used = min(amount, draws[i]["length"] - age[i])
        age[i] += used
        free -= used

    if mode in ("fixed", "first_window"):
        for i in range(n):
            advance(i, rate if mode == "fixed" else step)
    while mode != "fixed" and free >= step:
        curves = {}
        for i, a in enumerate(age):
            if a >= draws[i]["length"]:
                continue
            p = forecasts[i][a // step]
            limit = min(cap - a, free) // step
            curves[i] = {j * step: p[j] - p[0] for j in range(limit + 1)}
        if not curves:
            break
        plan = knapsack(curves, free)
        if mode == "initial":
            for i, amount in plan.items():
                advance(i, amount)
            break
        selected = rank_plan(curves, plan)[:capacity]
        if not selected:
            result["no_positive_gain"] += 1
            break
        result["rounds"] += 1
        result["paused"] += len((waiting & curves.keys()) - set(selected))
        waiting = set(selected)
        for i in selected:
            if plan[i] > quantum:
                plans.append((i, age[i] + plan[i]))
            advance(i, min(plan[i], quantum))
    result["long_plans"] = len(plans)
    result["abandoned"] = sum(age[i] < min(goal, draws[i]["length"]) for i, goal in plans)
    for draw, a in zip(draws, age, strict=True):
        j = (a + step - 1) // step
        y = draw["success"][j]
        result["correct"] += y
        result["improved"] += y > draw["success"][0]
        result["harmed"] += y < draw["success"][0]
        result["spent"] += a
        result["zero"] += a == 0
        result["eos"] += draw["eos"] and a == draw["length"]
        result["forced"] += draw["sources"][j] != "natural"
        result["answer_tokens"] += draw["answer_tokens"][j]
    assert 0 <= free == rate * n - result["spent"]
    return result


def age_baseline(source, cap, step):
    """Compute training means at the same prefix length, with no hidden states."""
    sums = Counter()
    counts = Counter()
    with (source / "train.jsonl").open() as stream:
        for row in map(json.loads, stream):
            for draw in row["draws"]:
                for j in range((draw["length"] + step - 1) // step):
                    counts[j] += 1
                    for k, y in enumerate(draw["success"][j:]):
                        sums[j, k] += y
    return [
        [sums[j, k] / counts[j] for k in range(cap // step - j + 1)] if counts[j] else None
        for j in range(cap // step)
    ]


@torch.inference_mode()
def replay(predictor, source, model, rates, capacity, quantum, batch_size):
    path = predictor / "predictor.json"
    meta = read(path)["metadata"]
    net = LiveGainPredictor(path, fingerprint(model_files(model)))
    if digest(source / "source.json") != meta["source_sha256"] or any(
        digest(source / (key + ".jsonl")) != meta["source_hashes"][key]
        for key in ("train", "validation")
    ):
        raise ValueError("wrong replay trajectories")
    ids = set(meta["partition"]["replay"])
    with (source / "validation.jsonl").open() as stream:
        rows = [row for row in map(json.loads, stream) if row["sample_id"] in ids]
    if not ids or len(rows) != len(ids) or ids.intersection(meta["partition"]["selection"]):
        raise ValueError("wrong replay split")
    cap, step = net.cap, net.interval
    with TemporaryDirectory(prefix="vbl-live-gain-replay-") as temp:
        features = extract_groups({"replay": rows}, meta, model, Path(temp), batch_size)["replay"]
        data = annotate(features, rows, meta)
        starts = (data.age == 0).nonzero().flatten().tolist()

        def predictions():
            values = [row for x in data.states.split(1024) for row in net.predict(x)]
            return [values[a:b] for a, b in zip(starts, starts[1:] + [len(values)], strict=True)]

        main = predictions()
        weights = predictor / "bce_only/head.safetensors"
        if digest(weights) != read(predictor / "selection.json")["bce_only"]["sha256"]:
            raise ValueError("BCE control weights changed")
        net.model.load_state_dict(load(weights.read_bytes()))
        control = predictions()

    baselines = age_baseline(source, cap, step)
    choices = {
        "fixed": (main, "fixed"),
        "initial": (main, "initial"),
        "bce_only": (control, "rolling"),
        "first_window": (main, "first_window"),
        "live_gain": (main, "rolling"),
    }
    if all(baselines[j] is not None for j in range(int(data.age.max()) // step + 1)):
        choices["age_only"] = ([baselines] * len(starts), "rolling")
    draws = meta["samples_per_question"]
    runs = {}
    for name, (paths, mode) in choices.items():
        runs[name] = {}
        for rate in rates:
            total = Counter()
            for j in range(draws):
                for i in range(0, len(rows), batch_size):
                    batch = rows[i : i + batch_size]
                    total.update(
                        simulate(
                            [r["draws"][j] for r in batch],
                            [paths[k * draws + j] for k in range(i, i + len(batch))],
                            cap,
                            step,
                            rate,
                            capacity,
                            quantum,
                            mode,
                        )
                    )
            runs[name][rate] = dict(total)
    return dict(
        questions=len(rows),
        draws=draws,
        prefixes=len(data.age),
        capacity=capacity,
        quantum=quantum,
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictor", "source", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rates", nargs="+", type=int, default=[128, 192])
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--quantum", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    print(json.dumps(replay(**vars(parser.parse_args())), indent=2))
