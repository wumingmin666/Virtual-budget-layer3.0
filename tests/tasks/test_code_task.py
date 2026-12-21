"""Unit tests for CodeTask and CodeAnswerContract (code_python@1)."""

from __future__ import annotations

import pytest

from vbl_tasks import CodeAnswerContract, CodeTask, TaskInput, normalize_python_code
from vbl_workflows.model_io import OutputProtocol


def test_code_task_prompt_and_validation() -> None:
    task = CodeTask.python()
    item = TaskInput("mbpp-1", {"question": "Return x + 1.\nTests:\nassert f(1) == 2"})
    prompt = task.build_prompt(item)
    assert "```python" in prompt.content
    assert "assert f(1) == 2" in prompt.content
    assert task.contract.name == "code_python@1"
    assert task.contract.constraint is None

    with pytest.raises(ValueError):
        task.build_prompt(TaskInput("mbpp-2", {"text": "missing question"}))


def test_resolve_boundary_closed_fences_picks_last() -> None:
    contract = CodeAnswerContract()
    text = (
        "Draft:\n```python\ndef f(x):\n    return x\n```\n"
        "Corrected:\n```python\ndef f(x):\n    return x + 1\n```\nDone."
    )
    res = contract.resolve_boundary(text, eos=False)
    assert res.valid
    assert res.extraction == "last_closed_fence"
    assert res.canonical == "def f(x):\n    return x + 1"


def test_resolve_boundary_unclosed_fence_before_eos_forces_finalization() -> None:
    contract = CodeAnswerContract()
    truncated = "Here is the code:\n```python\ndef f(x):\n    return x + "
    res = contract.resolve_boundary(truncated, eos=False)
    assert not res.valid
    assert res.status == "incomplete"

    # Even if an earlier closed block exists, a truncated trailing fence is incomplete before EOS.
    superseded = "```python\ndef f(x):\n    return 0\n```\nActually:\n```python\ndef f(x):\n"
    res2 = contract.resolve_boundary(superseded, eos=False)
    assert not res2.valid
    assert res2.status == "incomplete"


def test_resolve_boundary_bare_and_unclosed_after_eos() -> None:
    contract = CodeAnswerContract()
    unclosed_valid = "```python\ndef f(x):\n    return x * 2\n"
    res = contract.resolve_boundary(unclosed_valid, eos=True)
    assert res.valid
    assert res.extraction == "unclosed_fence_eos"
    assert res.canonical == "def f(x):\n    return x * 2"

    bare = "Sure! Here is the function:\ndef f(x):\n    return x * 2\nHope that helps!"
    res_bare = contract.resolve_boundary(bare, eos=True)
    assert res_bare.valid
    assert res_bare.extraction == "bare_python_eos"
    assert res_bare.canonical == "def f(x):\n    return x * 2"


def test_thinking_code_is_never_extracted_while_unclosed() -> None:
    proto = OutputProtocol("<think>", "</think>")
    text = "Let me draft:\n```python\ndef wrong():\n    return 0\n```\nWait..."
    assert proto.visible(text, opened=True) is None

    closed_text = text + "\n</think>\n```python\ndef right():\n    return 1\n```"
    visible = proto.visible(closed_text, opened=True)
    assert visible is not None
    res = CodeAnswerContract().resolve_boundary(visible, eos=True)
    assert res.valid
    assert res.canonical == "def right():\n    return 1"


def test_resolve_final_handles_closed_unclosed_and_syntax_error() -> None:
    contract = CodeAnswerContract()
    res_closed = contract.resolve_final("```python\ndef f(x):\n    return x\n```")
    assert res_closed.valid
    assert res_closed.extraction == "final_closed_fence"

    res_prefilled = contract.resolve_final("def f(x):\n    return x + 1\n```\nExtra prose.")
    assert res_prefilled.valid
    assert res_prefilled.extraction == "final_prefilled_fence"
    assert res_prefilled.canonical == "def f(x):\n    return x + 1"

    res_unclosed = contract.resolve_final("```python\ndef f(x):\n    return x\n")
    assert res_unclosed.valid
    assert res_unclosed.extraction == "final_unclosed_fence"

    res_bad = contract.resolve_final("```python\ndef f(x):\n    return (\n```")
    assert not res_bad.valid
    assert res_bad.status == "syntax_error"

    assert normalize_python_code("   \n  ") is None
