"""Validate the frozen GreedyFinish artifacts and pair results by GSM8K batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.analysis.paired import paired_delta
from tools.policies.greedy_finish.replay import shared_rows
from tools.policies.greedy_finish.scheduling import summarize_schedule
from vbl_experiments.manifest import digest, read, write
from vbl_policies.greedy_finish.predictor.checkpoint import load_head
from vbl_policies.greedy_finish.predictor.model import forecast
from vbl_policies.greedy_finish.training.labels import targets

CONTROLS = ("fixed", "round_robin")
TREATMENT = "greedy_finish"


def validate_samples(folder, source=None, config=None):
    meta = read(folder / "predictor.json")["metadata"]
    held_out = set(meta["partition"]["replay"])
    selected = set(meta["partition"]["selection"])
    if (
        not held_out
        or not selected
        or held_out & selected
        or len(held_out) + len(selected) != meta["validation_count"]
    ):
        raise ValueError("invalid split")
    data, replay_rows, x = shared_rows(folder, meta, source, config, include_train=True)
    train_ids = set(r["sample_id"] for r in data["train"])
    valid_ids = set(r["sample_id"] for r in data["validation"])
    if (
        len(train_ids) != meta["train_count"]
        or train_ids & valid_ids
        or selected | held_out != valid_ids
    ):
        raise ValueError("unexpected question sets")
    rows = data["train"] + data["validation"]
    if (
        len(rows) != meta["train_count"] + meta["validation_count"]
        or len({s["seed"] for r in rows for s in r["draws"]})
        != len(rows) * meta["samples_per_question"]
        or any(len(r["draws"]) != meta["samples_per_question"] for r in rows)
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
            eos_at_cap=sum(s["eos"] and s["length"] == meta["hard_cap"] for s in obs),
        )
    report = read(folder / "selection.json")
    y = (
        targets(replay_rows, meta["hard_cap"], meta["interval"], meta["samples_per_question"])
        .double()
        .numpy()
    )
    observed = np.cumsum(y, axis=1)[:, :-1].clip(0, 1)
    calibration = {"observed": observed.mean(0).tolist()}
    forecasts = {"prior": np.tile(report["prior"], (len(x), 1))}
    for name, model in report["selected"].items():
        forecasts[name] = forecast(load_head(folder, model, y.shape[1]), x).numpy()
    for name, p in forecasts.items():
        brier = observed * (1 - p) ** 2 + (1 - observed) * p**2
        calibration[name] = dict(
            brier=brier.mean().item(),
            by_endpoint=brier.mean(0).tolist(),
            predicted=p.mean(0).tolist(),
            bias=(p - observed).mean(0).tolist(),
        )
    return dict(splits=counts, calibration=calibration)


def replay_results(root, checkpoint, draws, questions, rates, batch_size):
    results = []
    for capacity, quanta in [(32, [8, 16, 32]), (2, [16])]:
        for rate in rates:
            for q in quanta:
                body = read(root / f"replay-{capacity}-{rate}-{q}.json")
                if (
                    body["checkpoint"] != checkpoint
                    or body["questions"] != questions
                    or body["draws"] != draws
                    or body["batch_size"] != batch_size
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
                        or len(cell["per_draw"]) != draws
                        or cell["tokens"] > rate * draws * questions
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


def cell_outcomes(folder, questions, batch_size):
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
        len(set(keys)) != questions
        or len(keys) != questions
        or len(set(batches)) != (questions + batch_size - 1) // batch_size
        or any(len(set(batches[i : i + batch_size])) != 1 for i in range(0, len(keys), batch_size))
    ):
        raise ValueError("unexpected test batching")
    return keys, np.asarray(observations, dtype=np.int64)


def scheduling_results(root):
    return summarize_schedule(root / "run")


def paired_results(root, checkpoint):
    report = read(root / "run/report/summary.json")
    manifest = read(root / "run/manifest.json")
    cfg = manifest["setting"]
    rates, seeds = cfg["reasoning_budgets_per_query"], cfg["seeds"]
    questions, batch_size = cfg["dataset"]["samples"], cfg["batch_size"]
    if (
        report["status"] != "complete"
        or manifest["layout"] != "runs"
        or cfg["dataset"]["split"] != "test"
        or report["setting_sha256"] != manifest["setting_sha256"]
        or len(report["runs"]) != len(rates) * len(seeds) * (1 + len(CONTROLS))
        or report["limit"] is not None
        or report["methods"][TREATMENT]["checkpoint"] != checkpoint
    ):
        raise ValueError("incomplete or mismatched test comparison")
    outputs = {}
    ordered = None
    for rate in rates:
        matrices = {}
        for name in (*CONTROLS, TREATMENT):
            cells = []
            for seed in seeds:
                keys, data = cell_outcomes(
                    root / f"run/runs/{name}/budget-{rate}/seed-{seed}", questions, batch_size
                )
                if ordered is not None and keys != ordered:
                    raise ValueError("question ordering mismatch")
                ordered = keys
                cells.append(data)
            matrix = matrices[name] = np.stack(cells)
            for j, field in enumerate(("natural_eos", "correct", "reasoning_tokens", "forced")):
                if int(matrix[:, :, j].sum()) != report["groups"][str(rate)][name][field]:
                    raise ValueError(f"bad aggregate {rate} {name} {field}")
        outputs[str(rate)] = {
            k: paired_delta(matrices[TREATMENT] - matrices[k], batch_size) for k in CONTROLS
        }
        outputs[str(rate)]["eos_missing_answer"] = int(matrices[TREATMENT][:, :, 4].sum())
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-only", action="store_true")
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    model_dir = args.predictor
    checkpoint = digest(model_dir / "predictor.json")
    result = dict(
        checkpoint=checkpoint, training=validate_samples(model_dir, args.source, args.config)
    )
    if not args.training_only:
        meta = read(model_dir / "predictor.json")["metadata"]
        if meta["smoke"]:
            raise ValueError("use --training-only for smoke diagnostics")
        setting = read(args.root / "run/manifest.json")["setting"]
        result.update(
            replay=replay_results(
                args.root,
                checkpoint,
                meta["samples_per_question"],
                len(meta["partition"]["replay"]),
                setting["reasoning_budgets_per_query"],
                setting["batch_size"],
            ),
            paired=paired_results(args.root, checkpoint),
            scheduling=scheduling_results(args.root),
        )
    write(args.output, result)
