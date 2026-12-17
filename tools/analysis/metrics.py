from __future__ import annotations

import json
import statistics

from vbl_evaluation.artifacts import read_run


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def current(path, rate, seed, fingerprint, *, diagnostics=None):
    config = read(path / "run_config.json")
    report = read(path / "evaluation/evaluation_summary.json")
    counts = report["counts"]
    run_id, _, predictions = read_run(path)
    totals = read(path / "workflow_summary.json")["totals"]
    if (
        run_id != report["run_id"]
        or config["metadata"]["setting_sha256"] != fingerprint
        or config["metadata"]["per_query"] != rate
        or config["workflow"]["reasoning_sampling"]["seed"] != seed
        or config["workflow"]["reasoning_policy"] != "FixedPolicy"
        or counts["scorable"] != totals["samples"]
        or counts["tokens"] != totals["total_output_tokens"]
    ):
        raise ValueError(f"inconsistent run or score coverage: {path}")
    scores = {
        q["key"]["sample_id"]: int(q["correct"]) for q in lines(path / "evaluation/scores.jsonl")
    }
    eos_forced = {p.key.sample_id for p in predictions if p.natural_completion and p.forced}
    at_cap = without_box = 0
    for row in lines(path / "predictions.jsonl"):
        answer = row["finalization"]
        if row["key"]["sample_id"] in eos_forced and r"\boxed" not in row["reasoning"]["text"]:
            without_box += 1
        capped = answer is not None and len(answer["token_ids"]) == answer["hard_cap"]
        at_cap += int(capped)
        if diagnostics is not None and (capped or not row["final_answer"]["valid"]):
            diagnostics.append(
                dict(
                    budget=rate,
                    seed=seed,
                    sample_id=row["key"]["sample_id"],
                    at_cap=capped,
                    text=answer["text"] if answer else None,
                    status=row["final_answer"]["status"],
                    stop_reason=answer["reason"] if answer else None,
                )
            )
    result = dict(
        version="v03",
        setting_sha256=fingerprint,
        budget=rate,
        seed=seed,
        samples=counts["samples"],
        correct=counts["correct"],
        valid=counts["valid"],
        natural_eos=counts["natural_eos"],
        eos_forced=len(eos_forced),
        eos_forced_correct=sum(scores[sid] for sid in eos_forced),
        eos_forced_without_box=without_box,
        reasoning_valid=counts["reasoning_valid"],
        reasoning_correct=counts["reasoning_correct"],
        forced=counts["forced"],
        forced_correct=counts["forced_correct"],
        answer_at_cap=at_cap,
        reasoning_budget=totals["reasoning_budget"],
        reasoning_tokens=totals["reasoning_tokens"],
        answer_budget=totals["answer_budget"],
        answer_tokens=totals["answer_tokens"],
        answer_prefill=totals["answer_prefill_input_tokens"],
        reasoning_runner_seconds=totals["reasoning_runner_seconds"],
        answer_runner_seconds=totals["answer_runner_seconds"],
        cell_wall_seconds=read(path / "timing.json")["cell_wall_seconds"],
    )
    return result, scores


def metrics(row):
    n, forced = row["samples"], row["forced"]
    tokens = row["reasoning_tokens"] + row["answer_tokens"]
    return dict(
        output_tokens=tokens,
        accuracy=row["correct"] / n,
        valid_rate=row["valid"] / n,
        eos_rate=row["natural_eos"] / n,
        forced_rate=forced / n,
        forced_accuracy=row["forced_correct"] / forced if forced else None,
        reasoning_utilization=row["reasoning_tokens"] / row["reasoning_budget"],
        answer_utilization=row["answer_tokens"] / row["answer_budget"],
        total_utilization=tokens / (row["reasoning_budget"] + row["answer_budget"]),
        tokens_per_sample=tokens / n,
        correct_per_1k=1000 * row["correct"] / tokens if tokens else None,
    )


def aggregate(cells):
    keys = (
        "samples correct valid natural_eos eos_forced reasoning_valid reasoning_correct "
        "eos_forced_correct eos_forced_without_box "
        "forced forced_correct answer_at_cap reasoning_budget reasoning_tokens answer_budget "
        "answer_tokens answer_prefill reasoning_runner_seconds answer_runner_seconds"
    ).split()
    totals = {k: sum(row[k] for row in cells) for k in keys}
    accuracies = [row["accuracy"] for row in cells]
    return {
        **totals,
        **metrics(totals),
        "accuracy_sd_pp": statistics.stdev(accuracies) * 100 if len(cells) > 1 else None,
    }


def changes(before, after):
    """Compare each question's number of correct answers across all seeds."""
    if before.keys() != after.keys():
        raise ValueError("different question sets")
    deltas = [after[k] - before[k] for k in before]
    return dict(
        improved=sum(x > 0 for x in deltas),
        unchanged=deltas.count(0),
        worse=sum(x < 0 for x in deltas),
        net_correct=sum(deltas),
    )
