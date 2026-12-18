"""The configured answer region applies to live requests, labels and replay."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl.backends.vllm import termination_options
from vbl.models import ModelAdapter
from vbl_experiments.training.answers import OfflineAnswers
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, OutputProtocol, ReasoningWorkflow, ScriptedModelAdapter
from vbl_workflows.probe import restore_prefixes


@pytest.mark.parametrize(
    "rule",
    [
        None,
        {},
        {"mode": "auto"},
        {"mode": "plain", "start": "x"},
        {"mode": "tagged", "start": "x"},
        {"mode": "tagged", "start": "x", "end": "x"},
        {"mode": "tagged", "start": None, "end": "x"},
    ],
)
def test_reject_invalid_protocol(rule):
    with pytest.raises(ValueError):
        OutputProtocol.from_config({"output_protocol": rule})


@pytest.mark.parametrize("tagged,closed", [(True, False), (True, True), (False, False)])
def test_identical_online_offline_and_restored_answers(tagged, closed):
    config = (
        {"output_protocol": {"mode": "tagged", "start": "[r]", "end": "[/r]"}} if tagged else {}
    )
    script = r"\boxed{3}" + (r"[/r]\boxed{4}" if closed else "")
    model = ScriptedModelAdapter({"q": script}, {"q": "7"}, assistant_prefix="[r]\n")
    task = NumericTask.boxed()
    inputs = (TaskInput("q", {"question": "q"}),)
    with VBLRuntime(FakeBackend()) as rt:
        flow = ReasoningWorkflow(
            rt,
            model,
            task,
            answer_budget=AnswerBudget.guaranteed(4),
            output_protocol=OutputProtocol.from_config(config),
        )
        row = flow.run(inputs, reasoning_budget=40, reasoning_hard_cap=40).predictions[0]
        first = row.reasoning
        service = OfflineAnswers.__new__(OfflineAnswers)
        service.io, service.task, service.inputs = flow.executor.model, task, {"q": inputs[0]}
        saved = restore_prefixes(flow, inputs, {"q": (first.input_ids, first.token_ids, True)}, 40)
        assert (
            row.reasoning_answer == service.natural("q", first.token_ids) == saved.resolutions["q"]
        )
        if tagged and not closed:
            assert row.reasoning_answer.status == "thinking"
            assert row.final_answer.canonical == "7"
            assert model.decode(row.finalization.input_ids).count("[/r]") == 1
        else:
            assert row.finalization is None
            assert row.final_answer.canonical == ("4" if closed else "3")


def test_preserve_only_special_markers():
    adapter = ModelAdapter.__new__(ModelAdapter)
    tokens = ["a", "[r]", "[/r]", "EOS"]
    adapter.tokenizer = SimpleNamespace(
        all_special_ids=[1, 2, 3],
        all_special_tokens=tokens[1:],
        convert_tokens_to_ids=tokens.index,
        decode=lambda ids, skip_special_tokens: "".join(
            tokens[i] for i in ids if not skip_special_tokens or not i
        ),
    )
    assert adapter.decode((1, 0, 2, 3)) == "a"
    assert adapter.decode((1, 0, 2, 3), preserve=("[r]", "[/r]")) == "[r]a[/r]"


@pytest.mark.parametrize(
    "method",
    ["greedy_gain", "live_gain", "live_correct", "live_finish", "greedy_finish", "knapsack_finish"],
)
def test_visibility_affects_only_answer_targets(method):
    protocol = import_module(f"vbl_policies.{method}.protocol").protocol
    cfg = dict(
        workflow=dict(reasoning_sampling={}, reasoning_hard_cap=32),
        model=dict(backend="test", dtype="bfloat16"),
        task={},
        evaluation={},
    )
    old = protocol(cfg)
    cfg["model"]["output_protocol"] = {"mode": "tagged", "start": "[r]", "end": "[/r]"}
    assert (old != protocol(cfg)) == (method in {"greedy_gain", "live_gain", "live_correct"})


@pytest.mark.parametrize("ignore,expected", [(True, []), (False, [7, 8])])
def test_exact_stop_set(ignore, expected):
    params = termination_options({8, 7}, ignore)
    assert params == {"ignore_eos": True, "stop_token_ids": expected}
