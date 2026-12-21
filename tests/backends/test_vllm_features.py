"""Opt-in contract for the single-process V1 worker."""

import os
from contextlib import contextmanager

import pytest

from vbl import (
    GenerationRequest,
    Grant,
    Hold,
    PoolSpec,
    QuerySpec,
    Reason,
    Reclaim,
    Resume,
    VBLRuntime,
)
from vbl.errors import ConflictError
from vbl.models import FeatureRequest


@pytest.fixture(scope="module")
def engine(request):
    if (
        request.config.getoption("--backend") != "vllm"
        or os.getenv("VLLM_USE_V2_MODEL_RUNNER") != "0"
    ):
        pytest.skip("requires explicit vLLM V1 runner")
    from vbl.backends.vllm import VLLMBackend

    b = VLLMBackend(
        request.config.getoption("--model"),
        max_model_len=2048,
        gpu_memory_utilization=request.config.getoption("--gpu-memory-utilization"),
    )
    with VBLRuntime(b) as rt:
        yield rt, b


@contextmanager
def pool(engine, name="p", budget=100):
    rt, b = engine
    rt.create_pool(PoolSpec(name, budget))
    try:
        yield rt, b
        rt.assert_invariants()
    finally:
        rt.close_pool(name)
        rt.release_pool(name)
        if not b._states:
            assert not b._reserved_blocks
            assert not b._hooks.ready and not b._hooks.permits and not b._hooks.pending_compute
            if b._engine is not None:
                assert not b._scheduler.requests and not worker(b).requests
                assert (
                    b._scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
                    == b._block_capacity
                )


def submit(rt, q="q", length=10, cap=32, p="p", seed=32):
    ids = tuple(range(101, 101 + length))
    rt.add_query(
        QuerySpec(q, p, cap),
        GenerationRequest(
            prompt_token_ids=ids, seed=seed, temperature=0.7, top_p=0.95, ignore_eos=True
        ),
    )


def worker(b):
    return b._engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner


def test_zero_sixteen_seventeen_eighteen(engine, monkeypatch):
    import torch

    with pool(engine) as (rt, b):
        submit(rt)
        w = worker(b)
        calls = []

        def count(obj, name):
            method = getattr(obj, name)

            def wrapper(*args, **kwargs):
                calls.append(name)
                return method(*args, **kwargs)

            monkeypatch.setattr(obj, name, wrapper)

        count(w.model, "compute_logits")
        count(w, "_sample")
        count(w, "_model_forward")
        rid = b._states["q"][0]
        for consumed in [0, 16]:
            before = rt.snapshot("p")
            calls.clear()
            for i in range(2):
                with rt.observe("p", [FeatureRequest("q", consumed)]) as f:
                    assert f.positions == (9 + consumed,) and f.hits == i
                    assert f.input_tokens == (0 if i else 1 if consumed else 10)
                    assert torch.count_nonzero(f.values)
                    f.values.zero_()
            assert rt.snapshot("p") == before and calls == ["_model_forward"]
            assert b._hooks.traces["q"].computed == 10 + consumed
            assert w.requests[rid].output_token_ids == list(rt.result("q").token_ids)
            n = 1 if consumed else 16
            rt.apply("p", Grant("q", n))
            calls.clear()
            for _ in range(n):
                rt.step()
            assert calls.count("_sample") == calls.count("compute_logits") == n
            assert calls.count("_model_forward") == n - 1
            assert not b._hooks.ready
            assert b._hooks.traces["q"].computed == 10 + consumed + n - 1
        rt.apply("p", Grant("q", 1))
        rt.step()
        trace = b._hooks.traces["q"]
        assert trace.computed == 27 and trace.prefill_count == len(trace.identities) == 1
        assert len(trace.output) == 18 and w.requests[rid].output_token_ids == trace.output


def test_chunks_reorder_and_seeded_pause(engine):
    import torch

    with pool(engine) as (rt, b):
        sizes = {str(i): 120 + 2 * i for i in range(32)}
        for q, n in sizes.items():
            submit(rt, q, n, seed=int(q) + 1)
        seq = list(reversed(sizes))
        chunks = b._hooks.observed_chunks
        with rt.observe("p", [FeatureRequest(q, 0) for q in seq]) as f:
            assert f.input_tokens == sum(sizes.values()) > 4096
            assert f.positions == tuple(sizes[q] - 1 for q in seq)
            assert len(torch.unique(f.values, dim=0)) == 32
        assert b._hooks.observed_chunks - chunks > 32
        assert all(rt.result(q).prefill_count == 1 for q in seq)
        w = worker(b)
        rid = b._states["1"][0]
        gen = w.requests[rid].generator
        rng = gen.get_state().clone()
        rt.apply("p", Grant("1", 2), Hold("1"), Grant("31", 3), Grant("0", 2))
        for _ in range(3):
            rt.step()
        assert torch.equal(rng, gen.get_state())
        rt.apply("p", Resume("1"))
        with rt.observe(
            "p", [FeatureRequest("31", 3), FeatureRequest("1", 0), FeatureRequest("0", 2)]
        ) as f:
            assert f.hits == 1 and f.input_tokens == 2
        rt.apply("p", Reclaim("1", 1), Grant("0", 1))
        rt.step()
        assert gen is w.requests[rid].generator and not torch.equal(rng, gen.get_state())
        assert len(rt.result("1").token_ids) == 1 and len(rt.result("0").token_ids) == 3
        rt.cancel_query("31")
        rt.cleanup()
        assert "31" not in b._states
    with pool(engine) as (rt, b):
        submit(rt, "1", 7, cap=1)
        with rt.observe("p", [FeatureRequest("1", 0)]) as f:
            assert not f.hits and f.positions == (6,)
        rt.apply("p", Grant("1", 1))
        rt.step()
        assert rt.result("1").reason is Reason.HARD_CAP


def test_cross_pool_and_revoke(engine, monkeypatch):
    with pool(engine) as (rt, b), pool(engine, "other"):
        submit(rt)
        submit(rt, "other", p="other")
        rt.apply("other", Grant("other", 4))
        original = b._engine.step

        def hold_during():
            rt.apply("p", Hold("q"))
            return original()

        monkeypatch.setattr(b._engine, "step", hold_during)
        with pytest.raises(ConflictError):
            rt.observe("p", [FeatureRequest("q", 0)])
        monkeypatch.undo()
        assert not rt.result("other").prefill_count
        rt.apply("p", Resume("q"), Grant("q", 2))
        for _ in range(2):
            rt.step()
        assert rt.snapshot("p").consumed and rt.snapshot("other").consumed
        a = rt.snapshot("p").consumed
        with rt.observe("p", [FeatureRequest("q", a)]):
            pass
        if a == 2:
            rt.apply("p", Grant("q", 1))
        reserve = rt.gate.reserve

        def cancel(qid):
            permit = reserve(qid)
            if qid == "q":
                rt.cancel_query(qid)
            return permit

        monkeypatch.setattr(rt.gate, "reserve", cancel)
        for _ in range(2):
            rt.step()
        assert rt.result("q").reason is Reason.CANCELLED
        assert rt.snapshot("p").consumed == a + 1


def test_failure_before_acceptance(engine, monkeypatch):
    with pool(engine) as (rt, b):
        submit(rt)
        with rt.observe("p", [FeatureRequest("q", 0)]):
            pass
        rt.apply("p", Grant("q", 2))

        def fail(*args, **kwargs):
            raise RuntimeError("projection failure")

        monkeypatch.setattr(worker(b).model, "compute_logits", fail)
        with pytest.raises(RuntimeError, match="projection failure"):
            rt.step()
        assert not rt.snapshot("p").in_flight and not rt.snapshot("p").consumed
        assert rt.result("q").reason is Reason.ERROR


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_segmented_trajectory(engine, temperature):
    outputs = []
    for mode in ("continuous", "split", "observe"):
        with pool(engine, budget=128) as (rt, b):
            rt.add_query(
                QuerySpec("q", "p", 160),
                GenerationRequest(
                    prompt="Explain 12 + 31 step by step.",
                    temperature=temperature,
                    top_p=0.95 if temperature else 1,
                    seed=32,
                    ignore_eos=True,
                ),
            )
            for n in [128] if mode == "continuous" else [16] * 8:
                if mode == "observe":
                    with rt.observe("p", [FeatureRequest("q", rt.snapshot("p").consumed)]):
                        pass
                rt.apply("p", Grant("q", n))
                for _ in range(n):
                    rt.step()
            result = rt.result("q")
            assert len(result.token_ids) == 128
            assert result.prefill_count == 1 and not result.recomputed_tokens
            assert not result.preemptions
            usage = result.feature_usage
            assert usage.observation_boundary_tokens == (7 if mode == "observe" else 0)
            assert usage.recovered_samples == (8 if mode == "observe" else 0)
            assert not usage.unused_observations
            outputs.append(result.token_ids)
    assert outputs[0] == outputs[1] == outputs[2]


def test_eos_at_limit(engine, monkeypatch):
    with pool(engine, budget=1) as (rt, b):
        rt.add_query(QuerySpec("q", "p", 1), GenerationRequest(prompt="Hello"))
        with rt.observe("p", [FeatureRequest("q", 0)]):
            pass
        w = worker(b)
        sample = w._sample

        def forced_eos(*args, **kwargs):
            output = sample(*args, **kwargs)
            output.sampled_token_ids.fill_(b.model_adapter.tokenizer.eos_token_id)
            return output

        monkeypatch.setattr(w, "_sample", forced_eos)
        rt.apply("p", Grant("q", 1))
        rt.step()
        assert rt.result("q").reason is Reason.EOS
        assert rt.snapshot("p").consumed == 1 and not rt.snapshot("p").in_flight


@pytest.mark.parametrize("action", ["cancel", "close"])
def test_stop_during_observation(engine, monkeypatch, action):
    with pool(engine) as (rt, b):
        submit(rt)
        w = worker(b)
        forward = w._model_forward

        def stop(*args, **kwargs):
            if action == "close":
                rt.close_pool("p")
            else:
                rt.cancel_query("q")
            return forward(*args, **kwargs)

        monkeypatch.setattr(w, "_model_forward", stop)
        with pytest.raises(ConflictError):
            rt.observe("p", [FeatureRequest("q", 0)])
        assert "q" not in b._states
        assert rt.result("q").feature_usage.unused_observations == 1
        assert not rt.snapshot("p").consumed


def test_real_workflow(engine):
    from vbl_policies import DeferredFixed
    from vbl_tasks import NumericTask, TaskInput
    from vbl_workflows import AnswerBudget, ReasoningWorkflow

    rt, b = engine

    def allocation(ctx):
        width = b.model_adapter.metadata.hidden_size
        assert b.capabilities.sample_recovery and b.capabilities.model_features[0].width == width
        assert ctx.features.values.shape == (2, width)
        x, y = ctx.snapshot.queries
        return {x: 2, y: 0}

    wf = ReasoningWorkflow(
        rt,
        b.model_adapter,
        NumericTask.boxed(),
        reasoning_policy=DeferredFixed(allocation),
        answer_budget=AnswerBudget.guaranteed(4),
        finalization_mode="constrained",
    )
    result = wf.run(
        [TaskInput(q, {"question": q}) for q in ("1+1?", "5+3?")],
        reasoning_budget=2,
        reasoning_hard_cap=4,
    )
    assert result.reasoning.consumed == 2
    assert result.reasoning.diagnostics["unused_observations"] == 1
    assert result.reasoning.diagnostics["recovered_samples"] == 1
    assert result.answering.consumed > 0
    assert not result.answering.diagnostics["observation_calls"]
    assert not b._states and not b._hooks.ready


def test_error_after_accepted_sample(engine, monkeypatch):
    with pool(engine) as (rt, b):
        submit(rt)
        with rt.observe("p", [FeatureRequest("q", 0)]):
            pass
        rt.apply("p", Grant("q", 2))
        step = b._engine.step

        def fail():
            step()
            raise RuntimeError("after acceptance")

        monkeypatch.setattr(b._engine, "step", fail)
        with pytest.raises(RuntimeError, match="after acceptance"):
            rt.step()
        assert not rt.snapshot("p").in_flight
        assert rt.snapshot("p").consumed == len(rt.result("q").token_ids) == 1
        assert rt.result("q").reason is Reason.ERROR
