import json

from vbl_evaluation.artifacts import read_run

from .manifest import digest, fingerprint, read


def validate_cell(path, manifest, method, rate, seed):
    done = read(path / "completed.json")
    files = done["files"]
    required = {
        "predictions.jsonl",
        "run_config.json",
        "workflow_summary.json",
        "timing.json",
        "evaluation/scores.jsonl",
        "evaluation/evaluation_summary.json",
    }
    if not required.issubset(files) or any(
        not (path / f).is_file() or digest(path / f) != h for f, h in files.items()
    ):
        raise ValueError(f"bad cell checksums: {path}")
    cfg = manifest["setting"]
    opts = read(path / "run_config.json")
    meta = opts["metadata"]
    report = read(path / "evaluation/evaluation_summary.json")
    run_id, total, rows = read_run(path)
    summary = read(path / "workflow_summary.json")
    answer = cfg["workflow"]["answer_budget"]["max_tokens"]
    n = cfg.get("limit", cfg["dataset"]["samples"])
    size = cfg["batch_size"]
    if fingerprint([[r.key.dataset_id, r.key.split, r.key.sample_id] for r in rows]) != manifest[
        "sample_order"
    ] or [b["samples"] for b in summary["batches"]] != [
        min(size, n - i) for i in range(0, n, size)
    ]:
        raise ValueError("sample order or batch coverage mismatch")
    for batch in summary["batches"]:
        if (
            not batch["complete"]
            or batch["reasoning_budget"] != rate * batch["samples"]
            or batch["reasoning_tokens"] > batch["reasoning_budget"]
            or batch["answer_budget"] != answer * batch["samples"]
            or batch["answer_tokens"] > batch["answer_budget"]
        ):
            raise ValueError("inconsistent archived budget")
    if not (
        meta["experiment_id"] == manifest["experiment_id"]
        and done["setting_sha256"] == meta["setting_sha256"] == manifest["setting_sha256"]
        and run_id == done["run_id"] == report["run_id"]
        and opts["workflow"]["reasoning_sampling"]["seed"] == seed
        and opts["workflow"]["method_id"] == meta["policy"] == method
        and meta["method"] == manifest["methods"][method]
        and meta["per_query"] == rate
        and len({row.key for row in rows}) == n == len(rows) == report["counts"]["scorable"]
        and report["counts"]["tokens"] == summary["totals"]["total_output_tokens"] <= total
    ):
        raise ValueError(f"invalid cell identity or coverage: {path}")
    with (path / "evaluation/scores.jsonl").open() as f:
        for row, score in zip(rows, map(json.loads, f), strict=True):
            if not score["scorable"] or score["key"] != dict(
                dataset_id=row.key.dataset_id, split=row.key.split, sample_id=row.key.sample_id
            ):
                raise ValueError("wrong score key")


def audit(result, rate, cap):
    stage = result.reasoning
    if (
        stage.consumed > rate * len(result.predictions)
        or result.answering.consumed > result.plan.answer_budget
    ):
        raise RuntimeError("batch budget exceeded")
    if not result.complete:
        raise RuntimeError(f"incomplete generation in {result.batch_id}")
    for p in result.predictions:
        r, a = p.reasoning, p.finalization
        if (
            (r.allocation is not None and r.output_tokens > r.allocation)
            or r.output_tokens > r.hard_cap
            or (a and a.output_tokens > cap)
            or any(s and s.granted - s.recycled != s.output_tokens for s in (r, a))
        ):
            raise RuntimeError(f"budget violation for {p.sample_id}")
        if p.reasoning_answer.valid and a:
            raise RuntimeError(f"redundant finalization for {p.sample_id}")
        if result.plan.spec.mode == "guaranteed" and not p.reasoning_answer.valid and not a:
            raise RuntimeError(f"missing guaranteed finalization for {p.sample_id}")
        if any(
            s
            and (
                (s.output_tokens and s.prefill_count != 1)
                or s.prefill_count > 1
                or s.recomputed_tokens
                or s.preemptions
            )
            for s in (r, a)
        ):
            raise RuntimeError(f"unexpected prefill or preemption for {p.sample_id}")
