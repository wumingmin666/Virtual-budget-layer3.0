"""Unit tests for MultipleChoiceTask and MultipleChoiceAnswerContract (choice_abcde@1)."""

from __future__ import annotations

import pytest

from vbl_tasks import (
    MultipleChoiceAnswerContract,
    MultipleChoiceTask,
    TaskInput,
    normalize_choice_answer,
)
from vbl_workflows.model_io import OutputProtocol


def test_choice_task_prompt_and_constraint() -> None:
    task = MultipleChoiceTask.abcde()
    item = TaskInput(
        "csqa-1", {"question": "Where are books kept?\n\nOptions:\nA. river\nB. library"}
    )
    prompt = task.build_prompt(item)
    assert "Final Answer:" in prompt.content
    assert "B. library" in prompt.content
    assert task.contract.name == "choice_abcde@1"
    assert task.contract.constraint == ("choice", ("A", "B", "C", "D", "E"))

    with pytest.raises(ValueError):
        task.build_prompt(TaskInput("csqa-2", {"stem": "missing"}))


def test_normalize_choice_answer_strict() -> None:
    assert normalize_choice_answer("b") == "B"
    assert normalize_choice_answer("(C)") == "C"
    assert normalize_choice_answer("**D.**") == "D"
    assert normalize_choice_answer("Option E") == "E"
    assert normalize_choice_answer(r"\text{A}") == "A"
    assert normalize_choice_answer("F") is None
    assert normalize_choice_answer("A or B") is None
    assert normalize_choice_answer("") is None


def test_resolve_boundary_marks_ambiguity_and_truncation() -> None:
    contract = MultipleChoiceAnswerContract()

    ok = contract.resolve_boundary("Option A is wrong, library fits.\nFinal Answer: B", eos=True)
    assert ok.valid and ok.canonical == "B"

    ok_text = contract.resolve_boundary("Reasoning...\nFinal Answer: (C) kitchen.", eos=True)
    assert ok_text.valid and ok_text.canonical == "C"

    boxed = contract.resolve_boundary(r"Therefore \boxed{D}.", eos=False)
    assert boxed.valid and boxed.canonical == "D"

    # Mentions in body without explicit final marker must not be misread as an answer.
    body_only = contract.resolve_boundary("Option A is plausible, unlike B or C.", eos=True)
    assert not body_only.valid and body_only.status == "missing"

    # Truncated before EOS without newline after Final Answer line is incomplete.
    trunc = contract.resolve_boundary("Thinking...\nFinal Answer: B", eos=False)
    assert not trunc.valid and trunc.status == "incomplete"

    # Conflicting final markers are ambiguous.
    conflict = contract.resolve_boundary("Answer: A\nFinal Answer: B", eos=True)
    assert not conflict.valid and conflict.status == "ambiguous"


def test_thinking_choice_isolated_and_resolve_final() -> None:
    proto = OutputProtocol("<think>", "</think>")
    assert proto.visible("Final Answer: A", opened=True) is None
    visible = proto.visible("Maybe A.\n</think>\nFinal Answer: E", opened=True)
    assert visible is not None
    res = MultipleChoiceAnswerContract().resolve_boundary(visible, eos=True)
    assert res.valid and res.canonical == "E"

    contract = MultipleChoiceAnswerContract()
    assert contract.resolve_final("C").canonical == "C"
    assert contract.resolve_final("Final Answer: (D) desk").canonical == "D"
    assert not contract.resolve_final("not a letter").valid


def test_choice_abcdefghij_and_markdown_heading_markers() -> None:
    task = MultipleChoiceTask.abcdefghij()
    assert task.contract.name == "choice_abcdefghij@1"
    assert task.contract.constraint == ("choice", tuple("ABCDEFGHIJ"))

    contract = task.contract
    for text, expected in (
        ("Reasoning...\n\n---\n\n### Final Answer: H", "H"),
        ("Analysis...\n### **Final Answer: F**", "F"),
        ("Steps...\n### **Final Answer: D. Oral dexamethasone therapy**", "D"),
        ("Analysis...\n> Final Answer: J", "J"),
        ("### Final Answer:\nThe answer is option F.\n\nFinal Answer: F", "F"),
    ):
        res = contract.resolve_boundary(text, eos=True)
        assert res.valid and res.canonical == expected, (text, res)

    assert not contract.resolve_boundary("Reasoning...\n### Final Answer: K", eos=True).valid
    assert contract.resolve_final("I").canonical == "I"
