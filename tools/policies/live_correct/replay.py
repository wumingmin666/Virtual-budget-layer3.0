"""Replay unseen natural trajectories after selection. No forced-answer probes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from vbl_experiments.manifest import read, write
from vbl_policies.common.optimization import knapsack, rank_plan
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
def replay(predictor, source, model, rates, capacity, quantum, batch_size, config=None):
    path = predictor / "predictor.json"
    meta = read(path)["metadata"]
    from tools.policies.shared_replay import held_out

    with torch.inference_mode(False):
        rows, features = held_out(predictor, source, "live_correct", model, config)
    net = LiveCorrectPredictor(path, meta["model_sha256"])
    step, cap = net.interval, net.cap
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
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rates", nargs="+", type=int, default=[128, 192])
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--quantum", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = replay(**args)
    if output:
        write(output, report)
    else:
        print(json.dumps(report, indent=2))
