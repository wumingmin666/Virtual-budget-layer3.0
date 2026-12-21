"""Unit tests for CodeExecutionScorer sandbox isolation, timeouts, and Evaluator integration."""

from __future__ import annotations

import json

from vbl_evaluation import CodeExecutionScorer, Evaluator, build_scorer, parse_code_reference
from vbl_evaluation.artifacts import ArchivedPrediction
from vbl_tasks import AnswerResolution, SampleKey


def _ref(tests: list[str], setup: str = "") -> str:
    return json.dumps({"setup": setup, "tests": tests}, ensure_ascii=False)


def _ans(code: str) -> AnswerResolution:
    return AnswerResolution(True, "valid", code, "last_closed_fence", code, code)


def test_code_scorer_pass_fail_setup_and_build() -> None:
    scorer = build_scorer({"method": "code_execution", "timeout_seconds": 3.0})
    assert isinstance(scorer, CodeExecutionScorer)
    assert scorer.configuration()["method"] == "code_execution"

    ref = _ref(
        ["assert add_one(1) == 2", "assert add_one(10) == 11"],
        setup="import math\nOFFSET = 1",
    )
    assert scorer.can_score_reference(ref)
    assert parse_code_reference(ref) is not None

    ok = scorer.score(_ans("def add_one(x):\n    print('noisy')\n    return x + OFFSET"), ref)
    assert ok.correct is True

    bad = scorer.score(_ans("def add_one(x):\n    return x + 2"), ref)
    assert bad.correct is False
    assert bad.reason == "assertion_failed"

    err = scorer.score(_ans("def add_one(x):\n    return 1 / 0"), ref)
    assert err.correct is False
    assert err.reason == "runtime_error"

    syntax = scorer.score(_ans("def add_one(x):\n    return ("), ref)
    assert syntax.correct is False
    assert syntax.reason == "syntax_error"


def test_code_scorer_timeout_memory_and_sandbox_guards() -> None:
    scorer = CodeExecutionScorer(timeout_seconds=1.0, memory_limit_mb=512)
    ref = _ref(["assert f() == 1"])

    loop = scorer.score(_ans("def f():\n    while True:\n        pass"), ref)
    assert loop.correct is False
    assert loop.reason == "timeout"

    mem = scorer.score(_ans("def f():\n    a = [0] * (10**9)\n    return len(a)"), ref)
    assert mem.correct is False
    assert mem.reason in ("memory_error", "runtime_error", "timeout")

    blocked = scorer.score(_ans("import os\ndef f():\n    os.system('echo hi')\n    return 1"), ref)
    assert blocked.correct is False
    assert blocked.reason == "sandbox_violation"


def test_code_scorer_with_evaluator() -> None:
    scorer = CodeExecutionScorer(timeout_seconds=3.0)
    ev = Evaluator(scorer)
    key = SampleKey("mbpp", "test", "mbpp-11")
    ref_str = _ref(
        [
            'assert remove_Occ("hello", "l") == "heo"',
            'assert remove_Occ("abcda", "a") == "bcd"',
        ]
    )
    code = (
        "def remove_Occ(s, ch):\n"
        "    i = s.find(ch)\n"
        "    j = s.rfind(ch)\n"
        "    return s[:i] + s[i+1:j] + s[j+1:] if i != -1 and i != j else s\n"
    )
    pred = ArchivedPrediction(
        key=key,
        reasoning_answer=_ans(code),
        final_answer=_ans(code),
        total_output_tokens=42,
        forced=False,
        natural_completion=True,
    )

    class _Ref:
        def __init__(self) -> None:
            self.key = key
            self.answer = ref_str

    report = ev.evaluate([pred], [_Ref()], total_budget=100, run_id="test-run")
    assert report.accuracy == 1.0
    assert report.counts["scorable"] == 1
    assert report.counts["correct"] == 1
