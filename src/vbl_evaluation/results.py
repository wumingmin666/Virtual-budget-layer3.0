from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from vbl_tasks import AnswerResolution, SampleKey


class ReferenceView(Protocol):
    @property
    def key(self) -> SampleKey: ...
    @property
    def answer(self) -> str: ...


class PredictionView(Protocol):
    @property
    def key(self) -> SampleKey: ...
    @property
    def reasoning_answer(self) -> AnswerResolution: ...
    @property
    def final_answer(self) -> AnswerResolution: ...
    @property
    def total_output_tokens(self) -> int: ...
    @property
    def forced(self) -> bool: ...
    @property
    def natural_completion(self) -> bool: ...
    @property
    def complete(self) -> bool: ...


@dataclass(frozen=True)
class ScoreResult:
    key: SampleKey
    prediction: str | None
    reference: str | None
    correct: bool | None
    reasoning_correct: bool | None
    reason: str | None
    scorable: bool


@dataclass(frozen=True)
class EvaluationReport:
    scores: tuple[ScoreResult, ...]
    metrics: dict[str, float | None]
    counts: dict[str, int]
    ratios: dict[str, tuple[int, int]]
    scorer: dict[str, object]
    extra_references: tuple[SampleKey, ...]
    run_id: str | None

    @property
    def accuracy(self) -> float | None:
        return self.metrics["accuracy"]

    def save(self, directory: Path | str) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        with (path / "scores.jsonl").open("x", encoding="utf-8") as out:
            for row in self.scores:
                out.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
        summary: dict[str, Any] = {
            "run_id": self.run_id,
            "scorer": self.scorer,
            "counts": self.counts,
            "ratios": self.ratios,
            "metrics": self.metrics,
            "extra_references": [asdict(k) for k in self.extra_references],
        }
        (path / "evaluation_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
