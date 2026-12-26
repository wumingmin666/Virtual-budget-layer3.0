"""Unit tests for ChoiceScorer and Evaluator integration."""

from __future__ import annotations

from vbl_evaluation import ChoiceScorer, Evaluator, build_scorer
from vbl_evaluation.artifacts import ArchivedPrediction
from vbl_tasks import AnswerResolution, SampleKey


def _ans(letter: str) -> AnswerResolution:
    return AnswerResolution(
        True, "valid", letter, "final_choice", letter, f"Final Answer: {letter}"
    )


def test_choice_scorer_and_build_scorer() -> None:
    scorer = build_scorer({"method": "choice_exact", "choices": ["A", "B", "C", "D", "E"]})
    assert isinstance(scorer, ChoiceScorer)
    assert scorer.configuration() == {
        "method": "choice_exact",
        "choices": ["A", "B", "C", "D", "E"],
    }

    assert scorer.can_score_reference("A")
    assert scorer.can_score_reference("e")
    assert not scorer.can_score_reference("F")
    assert not scorer.can_score_reference(None)

    assert scorer.score(_ans("B"), "B").correct is True
    assert scorer.score(_ans("B"), "C").correct is False
    assert scorer.score(AnswerResolution(False, "empty"), "B").correct is False
    assert scorer.score(_ans("B"), None).correct is None
    assert scorer.score(_ans("B"), "Z").correct is None


def test_choice_scorer_with_evaluator() -> None:
    ev = Evaluator(ChoiceScorer())
    k1 = SampleKey("csqa", "test", "q1")
    k2 = SampleKey("csqa", "test", "q2")
    preds = [
        ArchivedPrediction(k1, _ans("A"), _ans("A"), 20, False, True),
        ArchivedPrediction(k2, AnswerResolution(False, "missing"), _ans("D"), 30, True, False),
    ]

    class _Ref:
        def __init__(self, key: SampleKey, answer: str) -> None:
            self.key = key
            self.answer = answer

    report = ev.evaluate(preds, [_Ref(k1, "A"), _Ref(k2, "B")], total_budget=100, run_id="r1")
    assert report.accuracy == 0.5
    assert report.counts["scorable"] == 2
    assert report.counts["correct"] == 1
    assert report.counts["forced"] == 1


def test_choice_scorer_abcdefghij() -> None:
    scorer = build_scorer({"method": "choice_exact", "choices": list("ABCDEFGHIJ")})
    assert isinstance(scorer, ChoiceScorer)
    assert scorer.can_score_reference("J")
    assert not scorer.can_score_reference("K")
    assert scorer.score(_ans("H"), "H").correct is True
    assert scorer.score(_ans("H"), "I").correct is False
