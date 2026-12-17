"""Replay unseen natural trajectories after selection. No forced-answer probes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from vbl_experiments.manifest import digest, fingerprint, model_files, read
from vbl_policies.common.optimization import knapsack, rank_plan
from vbl_policies.common.prefix_states import extract_groups
from vbl_policies.live_correct import LiveCorrectPredictor
from vbl_policies.live_correct.predictor.model import probabilities
from vbl_policies.live_correct.training.labels import annotate
from vbl_policies.live_correct.training.trainer import binary_metrics, counts


def simulate(draws, forecasts, cap, step, rate, capacity, quantum):
    """Execute just the first grants. Completion labels are accessed only after EOS."""
    if min(rate, capacity, quantum, step) <= 0 or quantum % step or cap % step:
        raise ValueError("invalid replay grid")
    active = dict.fromkeys(range(len(draws)), 0)
    free = len(active) * rate
    result = Counter(questions=len(active), eos=0, valid=0, correct=0, spent=0, rounds=0)
    while active and free >= step:
        curves = {}
        for i, a in active.items():
            horizon = min(free, cap - a) // step
            row = forecasts[i][a // step]
            curves[i] = {0: 0.0, **{j * step: p for j, p in enumerate(row[:horizon], 1)}}
        plan = knapsack(curves, free)
        selected = rank_plan(curves, plan)[:capacity]
        if not selected:
            break
        result["rounds"] += 1
        for i in selected:
            draw = draws[i]
            spent = min(quantum, plan[i], draw["length"] - active[i])
            active[i] += spent
            free -= spent
            result["spent"] += spent
            if active[i] == draw["length"]:
                if draw["eos"]:
                    result["eos"] += 1
                    result["valid"] += int(draw["natural_valid"])
                    result["correct"] += int(draw["natural_correct"] is True)
                del active[i]
    return result


@torch.inference_mode()
def replay(predictor, source, model, rates, capacity, quantum, batch_size):
    path = predictor / "predictor.json"
    meta = read(path)["metadata"]
    net = LiveCorrectPredictor(path, fingerprint(model_files(model)))
    valid = source / "validation.jsonl"
    if (
        digest(source / "source.json") != meta["source_sha256"]
        or digest(valid) != meta["source_hashes"]["validation"]
    ):
        raise ValueError("wrong replay trajectories")
    ids = set(meta["partition"]["replay"])
    with valid.open() as stream:
        rows = [r for r in map(json.loads, stream) if r["sample_id"] in ids]
    if not ids or len(rows) != len(ids) or ids.intersection(meta["partition"]["selection"]):
        raise ValueError("wrong replay split")
    step, cap = net.interval, net.cap
    with TemporaryDirectory(prefix="vbl-live-correct-replay-") as temp:
        features = extract_groups({"replay": rows}, meta, model, Path(temp), batch_size)["replay"]
        data = annotate(features, rows, step)
        logits = torch.cat([net.model(x.float()) for x in data.states.split(1024)])
    q, _, c, valid_cdf, correct_cdf = probabilities(logits)
    eos_cdf = 1 - (1 - q).cumprod(-1)
    targets = {"eos": eos_cdf, "valid": valid_cdf, "correct": correct_cdf}
    starts = (data.age == 0).nonzero().flatten().tolist()
    draws = meta["samples_per_question"]
    runs = {}
    for objective, values in targets.items():
        curves = values.tolist()
        paths = [
            curves[start:end] for start, end in zip(starts, starts[1:] + [len(curves)], strict=True)
        ]
        runs[objective] = {}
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
                        )
                    )
            runs[objective][rate] = dict(total)
    return dict(
        questions=len(rows),
        draws=draws,
        capacity=capacity,
        quantum=quantum,
        supervision=counts(data),
        correctness=binary_metrics(c[data.valid, 0], data.correct[data.valid]),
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
