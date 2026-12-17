"""Read just the evaluation fields, validating identity, order and token accounting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vbl_tasks import AnswerResolution, SampleKey


@dataclass(frozen=True)
class ArchivedPrediction:
    key: SampleKey
    reasoning_answer: AnswerResolution
    final_answer: AnswerResolution
    total_output_tokens: int
    forced: bool
    natural_completion: bool
    complete: bool = True


def _identity(value: dict[str, Any], run_id: str) -> None:
    if value["schema_version"] != 1 or value["run_id"] != run_id:
        raise ValueError("inconsistent or unsupported prediction version/run")


def _check_batch(batch: dict[str, Any], reasoning: int, answering: int) -> None:
    for stage, consumed in (("reasoning", reasoning), ("answer", answering)):
        budget = batch[f"{stage}_budget"]
        if (
            type(budget) is not int
            or consumed > budget
            or consumed != batch[f"{stage}_tokens"]
            or budget - consumed != batch[f"unused_{stage}_budget"]
        ):
            raise ValueError(f"{stage} accounting mismatch")
    if (
        batch["total_budget"] != batch["reasoning_budget"] + batch["answer_budget"]
        or batch["total_output_tokens"] != reasoning + answering
    ):
        raise ValueError("batch count mismatch")


def read_run(directory: str | Path) -> tuple[str, int, list[ArchivedPrediction]]:
    path = Path(directory)
    summary = json.loads((path / "workflow_summary.json").read_text(encoding="utf-8"))
    if not summary["complete"] or not summary["batches"]:
        raise ValueError("cannot evaluate incomplete run")
    config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    run_id = config["run_id"]
    _identity(summary, run_id)
    _identity(config, run_id)
    digest = hashlib.sha256()
    rows = []
    totals: Counter[str] = Counter()
    seen_batches: set[str] = set()
    with (path / "predictions.jsonl").open("rb") as f:
        for batch in summary["batches"]:
            if (
                not batch["complete"]
                or batch["failed_queries"]
                or not batch["sample_ids"]
                or len(batch["sample_ids"]) != batch["samples"]
                or batch["batch_id"] in seen_batches
            ):
                raise ValueError("incomplete batch")
            seen_batches.add(batch["batch_id"])
            reasoning = answering = 0
            for sid in batch["sample_ids"]:
                line = f.readline()
                if not line:
                    raise ValueError("truncated predictions")
                digest.update(line)
                row = json.loads(line)
                _identity(row, run_id)
                key = SampleKey(**row["key"])
                if (
                    key != SampleKey(config["dataset_id"], config["split"], sid)
                    or row["batch_id"] != batch["batch_id"]
                ):
                    raise ValueError("prediction sample or batch mismatch")
                first = row["reasoning"]
                answer = row["finalization"]
                first_count = len(first["token_ids"])
                final_count = len(answer["token_ids"]) if answer is not None else 0
                count = first_count + final_count
                if count != row["total_output_tokens"]:
                    raise ValueError("prediction count mismatch")
                reasoning += first_count
                answering += final_count
                rows.append(
                    ArchivedPrediction(
                        key,
                        AnswerResolution(**row["reasoning_answer"]),
                        AnswerResolution(**row["final_answer"]),
                        count,
                        answer is not None,
                        first["reason"] == "natural_eos",
                    )
                )
            _check_batch(batch, reasoning, answering)
            for field in (
                "samples",
                "total_budget",
                "total_output_tokens",
                "reasoning_budget",
                "answer_budget",
                "reasoning_tokens",
                "answer_tokens",
                "unused_reasoning_budget",
                "unused_answer_budget",
                "failed_queries",
            ):
                totals[field] += batch[field]
        if f.read(1) or digest.hexdigest() != summary["sha256"]:
            raise ValueError("prediction digest mismatch")
    if any(summary["totals"][field] != count for field, count in totals.items()):
        raise ValueError("run totals mismatch")
    return run_id, totals["total_budget"], rows
