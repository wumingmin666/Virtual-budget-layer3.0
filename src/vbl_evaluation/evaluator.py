from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from vbl_tasks import SampleKey

from .artifacts import read_run
from .results import EvaluationReport, PredictionView, ReferenceView, ScoreResult
from .scorers import NumericScorer, Scorer


class Evaluator:
    def __init__(self, scorer: Scorer | None = None):
        self.scorer = NumericScorer() if scorer is None else scorer

    def evaluate_run(
        self, directory: Path | str, references: Iterable[ReferenceView]
    ) -> EvaluationReport:
        run_id, budget, predictions = read_run(directory)
        return self.evaluate(predictions, references, total_budget=budget, run_id=run_id)

    def evaluate(
        self,
        predictions: Iterable[PredictionView],
        references: Iterable[ReferenceView],
        *,
        total_budget: int | None = None,
        run_id: str | None = None,
    ) -> EvaluationReport:
        refs = {}
        for ref in references:
            if ref.key in refs:
                raise ValueError("duplicate reference key")
            refs[ref.key] = ref.answer
        seen: set[SampleKey] = set()
        sources: set[tuple[str, str]] = set()
        scores = []
        c: Counter[str] = Counter(missing_reference=0, invalid_reference=0)
        for p in predictions:
            if not p.complete:
                raise ValueError("cannot evaluate incomplete predictions")
            if p.key in seen:
                raise ValueError("duplicate prediction key")
            seen.add(p.key)
            sources.add((p.key.dataset_id, p.key.split))
            target = refs.pop(p.key, None)
            natural = self.scorer.score(p.reasoning_answer, target)
            final = self.scorer.score(p.final_answer, target)
            scorable = final.correct is not None
            scores.append(
                ScoreResult(
                    p.key,
                    p.final_answer.canonical,
                    target,
                    final.correct,
                    natural.correct,
                    final.reason,
                    scorable,
                )
            )
            if not scorable and final.reason:
                c[final.reason] += 1
            c.update(
                {
                    "samples": 1,
                    "scorable": int(scorable),
                    "correct": int(bool(final.correct)),
                    "reasoning_correct": int(bool(natural.correct)),
                    "natural_eos": int(p.natural_completion),
                    "reasoning_valid": int(p.reasoning_answer.valid),
                    "valid": int(p.final_answer.valid),
                    "forced": int(p.forced),
                    "forced_scorable": int(p.forced and scorable),
                    "forced_correct": int(p.forced and bool(final.correct)),
                    "tokens": p.total_output_tokens,
                    "scorable_tokens": p.total_output_tokens if scorable else 0,
                }
            )
        if not scores:
            raise ValueError("empty predictions")
        if any((k.dataset_id, k.split) not in sources for k in refs):
            raise ValueError("reference dataset version or split mismatch")
        c["extra_references"] = len(refs)
        n, labeled = c["samples"], c["scorable"]
        ratios = {
            "accuracy": (c["correct"], labeled),
            "reasoning_accuracy": (c["reasoning_correct"], labeled),
            "natural_completion_rate": (c["natural_eos"], n),
            "reasoning_valid_rate": (c["reasoning_valid"], n),
            "final_valid_rate": (c["valid"], n),
            "forced_answer_rate": (c["forced"], n),
            "forced_answer_accuracy": (c["forced_correct"], c["forced_scorable"]),
            "unanswered_rate": (n - c["valid"], n),
            "correct_per_1k_tokens": (1000 * c["correct"], c["scorable_tokens"]),
        }
        if total_budget is not None:
            if type(total_budget) is not int or total_budget < c["tokens"]:
                raise ValueError("invalid total budget")
            ratios["budget_utilization"] = (c["tokens"], total_budget)
        metrics = {k: num / den if den else None for k, (num, den) in ratios.items()}
        return EvaluationReport(
            tuple(scores),
            metrics,
            dict(c),
            ratios,
            self.scorer.configuration(),
            tuple(sorted(refs)),
            run_id,
        )
