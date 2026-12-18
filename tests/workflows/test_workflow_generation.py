"""Run on Fake by default, or select a local model with --backend and --model."""

from pathlib import Path

import pytest

from examples.generation import make_engine
from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl.errors import CapabilityError
from vbl_datasets import GSM8KAdapter, JsonlAdapter
from vbl_evaluation import Evaluator
from vbl_tasks import NumericTask
from vbl_workflows import (
    AnswerBudget,
    OutputProtocol,
    ReasoningWorkflow,
    RunWriter,
    ScriptedModelAdapter,
)

DATA = Path(__file__).parents[2] / "examples" / "data"


@pytest.fixture(scope="module")
def workflow_engine(request):
    name = request.config.getoption("--backend")
    model = request.config.getoption("--model")
    backend = FakeBackend() if name == "fake" else make_engine(name, model)
    adapter = (
        ScriptedModelAdapter(
            {"demo-1": "wait", "demo-2": "wait"}, {"demo-1": "56", "demo-2": "120"}
        )
        if name == "fake"
        else backend.model_adapter
    )
    with VBLRuntime(backend) as runtime:
        yield name, runtime, adapter, backend


@pytest.mark.parametrize("mode", ["prompt_only", "constrained"])
def test_workflow_backend(workflow_engine, mode, tmp_path):
    name, runtime, adapter, backend = workflow_engine
    task = NumericTask.boxed()
    data = [GSM8KAdapter(DATA / "gsm8k_sample.jsonl"), JsonlAdapter(DATA / "custom_sample.jsonl")]
    wf = ReasoningWorkflow(
        runtime,
        adapter,
        task,
        output_protocol=OutputProtocol(),
        answer_budget=AnswerBudget.guaranteed(16),
        finalization_mode=mode,
    )
    for dataset in data:
        batch = next(dataset.iter_batches(2))
        if mode == "constrained" and name != "vllm":
            with pytest.raises(CapabilityError):
                wf.run(batch.inputs, reasoning_budget=4, reasoning_hard_cap=8)
            assert not runtime._pools
            continue
        result = wf.run(batch.inputs, reasoning_budget=4, reasoning_hard_cap=8)
        assert result.complete and result.summary["forced_answer_queries"] == 2
        assert result.reasoning.consumed <= 4 and 0 < result.answering.consumed <= 32
        assert result.total_output_tokens <= 36
        with RunWriter(tmp_path / dataset.dataset_id) as writer:
            writer.append(result)
        evaluator = Evaluator()
        live = evaluator.evaluate(result.predictions, batch.references, total_budget=36)
        saved = evaluator.evaluate_run(tmp_path / dataset.dataset_id, batch.references)
        assert saved.scores == live.scores and saved.metrics == live.metrics
        for item, p in zip(batch.inputs, result.predictions, strict=True):
            first, answer = p.reasoning, p.finalization
            prefix = first.input_ids + first.token_ids
            assert answer.input_ids[: len(prefix)] == prefix
            assert first.prefill_count == answer.prefill_count == 1
            assert first.query_id != answer.query_id
            if name != "fake":
                text = adapter.render(task.build_prompt(item).content)
                assert (
                    tuple(adapter.tokenizer.encode(text, add_special_tokens=False))
                    == first.input_ids
                )
                suffix = task.finalization.instruction
                if text.rstrip().endswith("<think>") and "</think>" not in first.text:
                    assert p.reasoning_answer.status == "thinking"
                    suffix = "\n</think>" + suffix
                assert answer.input_ids[len(prefix) :] == tuple(
                    adapter.tokenizer.encode(suffix, add_special_tokens=False)
                )
            if mode == "constrained":
                assert p.final_answer.valid, (answer.text, answer.reason)
                assert p.answer_source == "forced"
        runtime.assert_invariants()
        assert not runtime._pools and not backend._states
        if name == "vllm":
            assert not backend._hooks.permits and not backend._reserved_blocks
