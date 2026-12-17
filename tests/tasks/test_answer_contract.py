import pytest

from vbl_tasks import MathPromptBuilder, NumericAnswerContract, NumericTask

contract = NumericAnswerContract()


@pytest.mark.parametrize(
    "raw,expected",
    [
        (r"\boxed{0.5}", "1/2"),
        (r"\boxed{50%}", "1/2"),
        (r"\boxed{\frac{1}{2}}", "1/2"),
        (r"\boxed{-3.2e-1}", "-8/25"),
        (r"\boxed{1,234}", "1234"),
        (r"\boxed{1} then \boxed{2} or \boxed{3", "2"),
        ("", None),
        ("12", None),
        (r"\boxed{5", None),
        (r"\boxed{1/0}", None),
        (r"\boxed{3,00}", None),
        (r"\boxed{1e9999999}", None),
        (r"\boxed{NaN}", None),
    ],
)
def test_numeric(raw, expected):
    answer = contract.resolve_reasoning(raw)
    assert answer.canonical == expected
    assert answer.valid == (expected is not None)
    assert not hasattr(answer, "correct")


@pytest.mark.parametrize("text", ["42 kg", "", r"\boxed{1}", "1/0", "42 or 43", "$42"])
def test_strict(text):
    assert not contract.resolve_final(text).valid


def test_rendering():
    assert contract.resolve_final(" 1/2\n").rendered == r"\boxed{1/2}"
    assert NumericTask.hash_numeric().contract.resolve_reasoning("a #### 55").canonical == "55"
    assert not contract.resolve_reasoning("#### 55").valid
    with pytest.raises(ValueError):
        NumericTask(MathPromptBuilder("#### {question}"))
