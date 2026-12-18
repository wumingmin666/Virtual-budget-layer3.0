"""Offline comparisons on held-out trajectories. Prepare private answers on demand."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from vbl_experiments.manifest import read, write
from vbl_policies.greedy_gain import allocate
from vbl_policies.greedy_gain.predictor.checkpoint import load_head
from vbl_policies.greedy_gain.predictor.model import forecast


def adjacent_control(curves, budget, w):
    steps = dict.fromkeys(curves, 1)
    for _ in range(budget // w - len(steps)):
        candidates = [
            (key, v[i + 1] - v[i]) for key, v in curves.items() if (i := steps[key]) + 1 < len(v)
        ]
        if not candidates:
            break
        key, gain = max(candidates, key=lambda pair: pair[1])
        if gain <= 0:
            break
        steps[key] += 1
    return {key: i * w for key, i in steps.items()}


def evaluate(rows, predictions, rate, w, size):
    draws = len(rows[0]["draws"])
    totals = defaultdict(lambda: defaultdict(float))
    for offset in range(0, len(rows), size):
        batch = rows[offset : offset + size]
        ids = [r["sample_id"] for r in batch]
        budget = rate * len(ids)
        plans = {"fixed": (dict.fromkeys(ids, rate), None)}
        for name, curves in predictions.items():
            scores = {sid: curves[sid] for sid in ids}
            jumps = []
            quotas = allocate(scores, budget, w, jumps=jumps)
            plans[name] = (quotas, scores)
            totals[name]["jumps"] += len(jumps)
            totals[name]["cross_jumps"] += sum(k > 1 for k in jumps)
            if name != "train_mean":
                plans[name + "_adjacent"] = (adjacent_control(scores, budget, w), scores)
        for name, (quotas, scores) in plans.items():
            for trial in range(draws):
                pairs = [(name, quotas)]
                if name == "main":
                    amounts = list(quotas.values())
                    Random(offset * draws + trial).shuffle(amounts)
                    pairs.append(("shuffled", dict(zip(ids, amounts, strict=True))))
                for key, plan in pairs:
                    t = totals[key]
                    for row in batch:
                        sid = row["sample_id"]
                        d = row["draws"][trial]
                        q = plan[sid]
                        i = q // w
                        t["first"] += int(q == w)
                        t["planned"] += q
                        t["used"] += min(q, d["length"])
                        t["answer"] += d["answer_tokens"][i]
                        t["correct"] += d["success"][i]
                        if scores is not None:
                            t["predicted"] += scores[sid][i]
    for t in totals.values():
        for key in ("correct", "used", "planned", "answer", "predicted", "first"):
            if key in t:
                t[key] /= draws
        t["accuracy"] = t["correct"] / len(rows)
        t["first_fraction"] = t.pop("first") / len(rows)
        t["returned"] = t["planned"] - t["used"]
        t["unplanned"] = len(rows) * rate - t["planned"]
        if "jumps" in t:
            t["cross_fraction"] = t["cross_jumps"] / t["jumps"] if t["jumps"] else None
    return totals


def replay(folder, source, rates, config=None):
    checkpoint = read(folder / "predictor.json")
    meta = checkpoint["metadata"]
    report = read(folder / "selection.json")
    from tools.policies.shared_replay import held_out

    if report["main"]["selected"] != checkpoint["model"]:
        raise ValueError("checkpoint and selection disagree")
    rows, states = held_out(folder, source, "greedy_gain", config=config)
    ids = [r["sample_id"] for r in rows]
    forecasts = {"train_mean": dict.fromkeys(ids, report["train_mean"])}
    w = meta["interval"]
    for name in ("main", "bce_control"):
        if name in report:
            net = load_head(folder, report[name]["selected"], meta["hard_cap"] // w + 1)
            forecasts[name] = dict(zip(ids, forecast(net, states).tolist(), strict=True))
    if any(rate % w or not w <= rate <= meta["hard_cap"] for rate in rates):
        raise ValueError("replay requires on-grid budgets")
    return dict(
        samples=len(rows),
        draws=meta["samples_per_question"],
        rates={
            rate: evaluate(rows, forecasts, rate, w, meta["acquisition"]["batch_size"])
            for rate in rates
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rates", type=int, nargs="+", default=[128, 192])
    args = parser.parse_args()
    report = replay(args.predictor, args.source, args.rates, args.config)
    if args.output:
        write(args.output, report)
    else:
        print(json.dumps(report, indent=2))
