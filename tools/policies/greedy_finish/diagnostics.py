"""Validate the frozen GreedyFinish artifacts and pair results by GSM8K batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from tools.analysis.paired import paired_delta
from tools.policies.greedy_finish.scheduling import summarize_schedule
from vbl_experiments.manifest import digest, read, write
from vbl_policies.greedy_finish.predictor.checkpoint import load_head
from vbl_policies.greedy_finish.predictor.model import forecast
from vbl_policies.greedy_finish.training.labels import targets

CONTROLS = ("fixed", "round_robin")
TREATMENT = "greedy_finish"
SEEDS = (0, 1, 2)
RATES = (128, 192)


def validate_samples(folder):
    meta = read(folder / "predictor.json")["metadata"]
    held_out = set(meta["partition"]["replay"])
    selected = set(meta["partition"]["selection"])
    if (len(held_out), len(selected)) != (300, 400) or held_out & selected or meta["smoke"]:
        raise ValueError("invalid split")
    data = {}
    for key in ("train", "validation"):
        path = folder / f"{key}.jsonl"
        if digest(path) != meta["source_hashes"][key]:
            raise ValueError("changed trajectories")
        with path.open() as f:
            data[key] = list(map(json.loads, f))
    train_ids = set(r["sample_id"] for r in data["train"])
    valid_ids = set(r["sample_id"] for r in data["validation"])
    if len(train_ids) != 6000 or train_ids & valid_ids or selected | held_out != valid_ids:
        raise ValueError("unexpected question sets")
    rows = data["train"] + data["validation"]
    if (
        len(rows) != 6700
        or len({s["seed"] for r in rows for s in r["draws"]}) != 134000
        or any(len(r["draws"]) != 20 for r in rows)
    ):
        raise ValueError("unexpected sampling")
    splits = dict(train=train_ids, selection=selected, replay=held_out)
    counts = {}
    for split, ids in splits.items():
        obs = [s for r in rows if r["sample_id"] in ids for s in r["draws"]]
        counts[split] = dict(
            questions=len(ids),
            draws=len(obs),
            tokens=sum(s["length"] for s in obs),
            eos=sum(s["eos"] for s in obs),
            eos_at_cap=sum(s["eos"] and s["length"] == 256 for s in obs),
        )
    report = read(folder / "selection.json")
    cache = folder / report["cache"]
    if digest(cache) != report["cache_sha256"]:
        raise ValueError("changed features")
    indices = [i for i, r in enumerate(rows) if r["sample_id"] in held_out]
    x = load_file(cache)["states"][indices]
    y = targets([rows[i] for i in indices], 256, 16, 20).double().numpy()
    observed = np.cumsum(y, axis=1)[:, :-1].clip(0, 1)
    calibration = {"observed": observed.mean(0).tolist()}
    forecasts = {"prior": np.tile(report["prior"], (len(x), 1))}
    for name, model in report["selected"].items():
        forecasts[name] = forecast(load_head(folder, model, 17), x).numpy()
    for name, p in forecasts.items():
        brier = observed * (1 - p) ** 2 + (1 - observed) * p**2
        calibration[name] = dict(
            brier=brier.mean().item(),
            by_endpoint=brier.mean(0).tolist(),
            predicted=p.mean(0).tolist(),
            bias=(p - observed).mean(0).tolist(),
        )
    return dict(splits=counts, calibration=calibration)


def replay_results(root, checkpoint):
    results = []
    for capacity, quanta in [(32, [8, 16, 32]), (2, [16])]:
        for rate in RATES:
            for q in quanta:
                body = read(root / f"replay-{capacity}-{rate}-{q}.json")
                if (
                    body["checkpoint"] != checkpoint
                    or body["questions"] != 300
                    or body["draws"] != 20
                    or body["batch_size"] != 32
                    or body["capacity"] != capacity
                ):
                    raise ValueError("invalid replay")
                items = {c["method"]: c for c in body["results"]}
                if set(items) != {"fixed", "round_robin", "prior", "mlp", "linear"}:
                    raise ValueError("missing replay control")
                for name, cell in items.items():
                    if (
                        cell["rate"] != rate
                        or cell["quantum"] != (None if name == "fixed" else q)
                        or len(cell["per_draw"]) != 20
                        or cell["tokens"] > rate * 6000
                    ):
                        raise ValueError("mismatched replay cell")
                    for field in ("tokens", "natural_eos"):
                        if sum(d[field] for d in cell["per_draw"]) != cell[field]:
                            raise ValueError("invalid replay totals")
                    results.append(
                        dict(
                            capacity=capacity,
                            rate=rate,
                            quantum=q,
                            method=name,
                            natural_eos=cell["natural_eos"],
                            tokens=cell["tokens"],
                            eos_per_1k_tokens=cell["eos_per_1k_tokens"],
                        )
                    )
    return results


def cell_outcomes(folder):
    with (
        (folder / "predictions.jsonl").open() as pred,
        (folder / "evaluation/scores.jsonl").open() as f,
    ):
        observations, keys, batches = [], [], []
        for r, score in zip(map(json.loads, pred), map(json.loads, f), strict=True):
            if score["key"] != r["key"] or not score["scorable"]:
                raise ValueError("score and prediction mismatch")
            keys.append(r["key"]["sample_id"])
            batches.append(r["batch_id"])
            step = r["reasoning"]
            observations.append(
                [
                    step["reason"] == "natural_eos",
                    score["correct"],
                    len(step["token_ids"]),
                    # Count attempts even when the final answer is invalid.
                    r["finalization"] is not None,
                    step["reason"] == "natural_eos"
                    and r["reasoning_answer"]["status"] == "missing",
                ]
            )
    if (
        len(set(keys)) != 1319
        or len(keys) != 1319
        or len(set(batches)) != 42
        or any(len(set(batches[i : i + 32])) != 1 for i in range(0, len(keys), 32))
    ):
        raise ValueError("unexpected test batching")
    return keys, np.asarray(observations, dtype=np.int64)


def scheduling_results(root):
    return summarize_schedule(root / "run")


def paired_results(root, checkpoint):
    report = read(root / "run/report/summary.json")
    if (
        report["status"] != "complete"
        or len(report["runs"]) != 18
        or report["limit"] is not None
        or report["methods"][TREATMENT]["checkpoint"] != checkpoint
    ):
        raise ValueError("incomplete or mismatched test comparison")
    outputs = {}
    ordered = None
    for rate in RATES:
        matrices = {}
        for name in (*CONTROLS, TREATMENT):
            cells = []
            for seed in SEEDS:
                keys, data = cell_outcomes(root / f"run/{name}/budget-{rate}/seed-{seed}")
                if ordered is not None and keys != ordered:
                    raise ValueError("question ordering mismatch")
                ordered = keys
                cells.append(data)
            matrix = matrices[name] = np.stack(cells)
            for j, field in enumerate(("natural_eos", "correct", "reasoning_tokens", "forced")):
                if int(matrix[:, :, j].sum()) != report["groups"][str(rate)][name][field]:
                    raise ValueError(f"bad aggregate {rate} {name} {field}")
        outputs[str(rate)] = {k: paired_delta(matrices[TREATMENT] - matrices[k]) for k in CONTROLS}
        outputs[str(rate)]["eos_missing_answer"] = int(matrices[TREATMENT][:, :, 4].sum())
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    model_dir = args.root / "training" / TREATMENT
    checkpoint = digest(model_dir / "predictor.json")
    result = dict(checkpoint=checkpoint, training=validate_samples(model_dir))
    if not args.training_only:
        result.update(
            replay=replay_results(args.root, checkpoint),
            paired=paired_results(args.root, checkpoint),
            scheduling=scheduling_results(args.root),
        )
    write(args.output, result)
