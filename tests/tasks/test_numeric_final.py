import pytest

from vbl_experiments.config import component_config
from vbl_experiments.execution import make_task
from vbl_workflows.model_io import ModelIO, OutputProtocol, ScriptedModelAdapter

task = make_task({"task": component_config("tasks", "numeric_final")})
contract = task.contract


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Final Answer: -42", "-42"),
        ("**Final Answer:** $1,200.50", "2401/2"),
        ("answer: **42** seconds.", "42"),
        ("The final answer is 42.", "42"),
        ("#### 42", "42"),
        ("Final Answer: 42\n#### 42", "42"),
        ("**Final Answer:**\n\\[\n\\boxed{\\frac{3}{4}}\n\\]", "3/4"),
        ("Final Answer: 25%", "1/4"),
        ("Answer: 42\nFinal Answer: 43", None),
        ("#### 500\nthen compute 800", None),
        ("Final Answer: 1 or 2", None),
        ("The total for 15 books is 1350 minutes", None),
        ("Answer: 4*2", None),
        ("Answer: 4_2", None),
        ("Answer: 4**2**", None),
        (r"Answer: 4\(2\)", None),
        ("Final Answer: 1 hour 30 minutes", None),
    ],
)
def test_final(text, expected):
    assert contract.resolve_reasoning(text).canonical == expected


def test_boundary():
    io = ModelIO(
        ScriptedModelAdapter({}),
        (),
        OutputProtocol.from_config(
            {"output_protocol": {"mode": "tagged", "start": "<think>", "end": "</think>"}}
        ),
    )
    assert io.resolve(task, "Final Answer: 1", True).status == "thinking"
    prefix = "Final Answer: 1</think>\nFinal Answer: 4"
    assert io.resolve(task, prefix, True, eos=False).status == "incomplete"
    assert io.resolve(task, prefix + "2\n", True, eos=False).canonical == "42"
    assert io.resolve(task, prefix, True, eos=True).canonical == "4"
    assert io.resolve(task, r"\boxed{42}", False, eos=False).canonical == "42"


def test_replay_boundary():
    from vbl import VBLRuntime
    from vbl.backends import FakeBackend
    from vbl_tasks import TaskInput
    from vbl_workflows import ReasoningWorkflow
    from vbl_workflows.probe import restore_prefixes

    item = TaskInput("a", {"question": "test"})
    with VBLRuntime(FakeBackend()) as rt:
        flow = ReasoningWorkflow(rt, ScriptedModelAdapter({}), task)
        prompt, _ = flow.executor.model.render(task.build_prompt(item))
        ids = tuple(map(ord, "Final Answer: 42"))
        for eos in [True, False]:
            stage = restore_prefixes(flow, [item], {"a": (prompt, ids, eos)}, 64)
            assert stage.resolutions["a"].valid == eos
