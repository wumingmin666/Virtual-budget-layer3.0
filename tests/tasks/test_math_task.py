"""Tests for general math tasks, answer contracts, equivalence scoring and dispatch."""

from __future__ import annotations

import json

import pytest

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_evaluation import Evaluator, MathScorer, NumericScorer, build_scorer
from vbl_experiments.dataset import load_data
from vbl_experiments.execution import make_task
from vbl_experiments.manifest import digest
from vbl_tasks import (
    AnswerResolution,
    MathAnswerContract,
    MathPromptBuilder,
    MathTask,
    normalize_math_answer,
)
from vbl_workflows import AnswerBudget, OutputProtocol, ReasoningWorkflow, ScriptedModelAdapter


def test_math_contract_extraction_and_normalization():
    contract = MathAnswerContract()
    assert contract.constraint is None

    cases = [
        (r"Steps...\boxed{\frac{1}{2}} then \boxed{\frac{\sqrt{3}}{2}}", r"\frac{\sqrt{3}}{2}"),
        (r"Answer is \boxed{\left( 3, \dfrac{\pi}{2} \right)}.", r"( 3, \frac{\pi}{2} )"),
        (
            r"Matrix: \boxed{\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}}",
            r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}",
        ),
        (r"Set: \boxed{\{1, 2\}}", r"\{1, 2\}"),
        (r"Short: \boxed{\frac43}", r"\frac{4}{3}"),
        (r"Radical: \boxed{11\sqrt2}", r"11\sqrt{2}"),
        (r"Interval: \boxed{(0, 9) \cup (9, 36)}", r"(0, 9) \cup (9, 36)"),
        (r"Text: \boxed{\text{Evelyn}}", r"\text{Evelyn}"),
    ]
    for text, expected in cases:
        res = contract.resolve_reasoning(text)
        assert res.valid, text
        assert res.canonical == expected
        assert res.rendered == rf"\boxed{{{expected}}}"

    # Unclosed box, empty box, missing box, empty string
    assert not contract.resolve_reasoning(r"Almost \boxed{\frac{1}{2}").valid
    assert contract.resolve_reasoning(r"Almost \boxed{\frac{1}{2}").status == "missing"
    assert not contract.resolve_reasoning(r"\boxed{   }").valid
    assert contract.resolve_reasoning(r"\boxed{   }").status == "invalid_math"
    assert contract.resolve_reasoning("No box here 42").status == "missing"
    assert contract.resolve_reasoning("   ").status == "empty"

    # Unclosed trailing box does not erase an earlier complete box
    earlier = contract.resolve_reasoning(r"\boxed{7} and then \boxed{8")
    assert earlier.valid and earlier.canonical == "7"


def test_math_contract_finalization_resolution():
    contract = MathAnswerContract()
    assert contract.resolve_final(r"\boxed{\frac{9}{5}}").canonical == r"\frac{9}{5}"
    assert contract.resolve_final("Final Answer: 3\\sqrt{13}").canonical == r"3\sqrt{13}"
    assert contract.resolve_final("Answer: $(3, 4]$.").canonical == "(3, 4]"
    assert not contract.resolve_final("   ").valid
    assert not contract.resolve_final(r"\frac{1}{2").valid


def test_math_scorer_level1_stdlib_and_dispatch():
    scorer = MathScorer(symbolic_backend="none")
    assert scorer.can_score_reference(r"\frac{\sqrt{3}}{2}")
    assert scorer.can_score_reference(r"\text{Evelyn}")
    assert not scorer.can_score_reference("")
    assert not scorer.can_score_reference(r"\frac{1}{2")

    def ok(val: str) -> AnswerResolution:
        norm = normalize_math_answer(val)
        assert norm is not None
        return AnswerResolution(True, "valid", val, "test", norm)

    assert scorer.score(ok("0.5"), r"\frac{1}{2}").correct is True
    assert scorer.score(ok(r"\frac{9}{5}"), r"1\frac{4}{5}").correct is True
    assert scorer.score(ok("0.0000672"), ".0000672").correct is True
    assert scorer.score(ok("Evelyn"), r"\text{Evelyn}").correct is True
    assert scorer.score(ok("90"), r"90^\circ").correct is True
    assert scorer.score(ok("42"), "43").correct is False
    assert scorer.score(AnswerResolution(False, "missing"), "42").correct is False
    assert scorer.score(ok("42"), None).correct is None
    assert scorer.score(ok("42"), "").correct is None

    assert isinstance(build_scorer({}), NumericScorer)
    assert isinstance(build_scorer({"strict": True}), NumericScorer)
    assert isinstance(
        build_scorer({"method": "math_equivalence", "symbolic_backend": "none"}), MathScorer
    )
    with pytest.raises(ValueError, match="evaluation method"):
        build_scorer({"method": "unknown"})


def test_math_task_workflow_and_experiment_dispatch(tmp_path):
    with pytest.raises(ValueError, match="format mismatch"):
        MathTask(MathPromptBuilder("Problem: {question}"))

    cfg = {
        "task": {
            "contract": "math_boxed@1",
            "template": "Solve with \\boxed{{}}.\n\nProblem:\n{question}",
            "policy": "native_default",
            "instruction": "\nFinal Answer: ",
        },
        "evaluation": {"method": "math_equivalence", "symbolic_backend": "none"},
    }
    task = make_task(cfg)
    assert isinstance(task, MathTask)

    data_file = tmp_path / "math.jsonl"
    rows = [
        {"unique_id": "m1", "problem": "Find sin(pi/3).", "answer": r"\frac{\sqrt{3}}{2}"},
        {"unique_id": "m2", "problem": "Who won?", "answer": r"\text{Evelyn}"},
    ]
    data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    load_cfg = {
        **cfg,
        "batch_size": 2,
        "dataset": {
            "format": "jsonl",
            "path": str(data_file),
            "sha256": digest(data_file),
            "dataset_id": "math-demo",
            "split": "development",
            "samples": 2,
            "fields": {
                "id_field": "unique_id",
                "input_fields": {"question": "problem"},
                "answer_field": "answer",
            },
        },
    }
    batches, refs = load_data(load_cfg)
    assert len(refs) == 2

    model = ScriptedModelAdapter(
        reasoning={
            "m1": r"<think>check \boxed{0}</think>\boxed{\frac{\sqrt{3}}{2}}",
            "m2": "<think>still thinking",
        },
        answers={"m2": r"\boxed{Evelyn}"},
    )
    with VBLRuntime(FakeBackend()) as rt:
        flow = ReasoningWorkflow(
            rt,
            model,
            task,
            answer_budget=AnswerBudget.guaranteed(max_tokens=32),
            finalization_mode="prompt_only",
            output_protocol=OutputProtocol("<think>", "</think>"),
        )
        result = flow.run(batches[0].inputs, reasoning_budget=200, reasoning_hard_cap=100)
    report = Evaluator(build_scorer(cfg["evaluation"])).evaluate(
        result.predictions, refs, total_budget=result.plan.total_budget
    )
    assert report.accuracy == 1.0
    assert result.predictions[0].answer_source == "natural"
    assert result.predictions[1].answer_source == "forced"


def test_math_scorer_with_math_verify():
    pytest.importorskip("math_verify")
    scorer = MathScorer(symbolic_backend="math_verify", timeout_seconds=3)
    assert scorer.configuration()["math_verify_version"] is not None

    def ok(val: str) -> AnswerResolution:
        norm = normalize_math_answer(val)
        assert norm is not None
        return AnswerResolution(True, "valid", val, "test", norm)

    pairs = [
        (r"\frac{1}{\sqrt{2}}", r"\frac{\sqrt{2}}{2}", True),
        (r"(3, \pi/2)", r"\left( 3, \frac{\pi}{2} \right)", True),
        (r"-q + p", r"p - q", True),
        (r"-5i + 6", r"6 - 5i", True),
        (r"(3, 4]", r"(3,4]", True),
        (r"[3, 4]", r"(3,4]", False),
        (r"-2, 1", r"1,-2", True),
        (r"5", r"x=5", True),
        (
            r"\begin{pmatrix}-1 & 0 \\ 0 & -1\end{pmatrix}",
            r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}",
            True,
        ),
        (
            r"\begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}",
            r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}",
            False,
        ),
    ]
    for pred, gold, expected in pairs:
        assert scorer.score(ok(pred), gold).correct is expected, (pred, gold)


def test_math_scorer_with_sympy_fallback():
    pytest.importorskip("sympy")
    scorer = MathScorer(symbolic_backend="sympy")

    def ok(val: str) -> AnswerResolution:
        norm = normalize_math_answer(val)
        assert norm is not None
        return AnswerResolution(True, "valid", val, "test", norm)

    assert scorer.score(ok(r"\frac{1}{\sqrt{2}}"), r"\frac{\sqrt{2}}{2}").correct is True
    assert scorer.score(ok("-q + p"), "p - q").correct is True
    assert scorer.score(ok("x + 1"), "x + 2").correct is False
