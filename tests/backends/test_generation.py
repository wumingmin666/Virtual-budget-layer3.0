"""Common execution contract. Select real engines with --backend and --model."""

from __future__ import annotations

import pytest

from examples.generation import build_requests, load_samples, make_engine
from vbl import (
    Finish,
    GenerationRequest,
    Grant,
    Hold,
    Lifecycle,
    PoolSpec,
    QuerySpec,
    Reason,
    Reclaim,
    Resume,
    StructuredOutputConstraint,
    Transfer,
    VBLRuntime,
)
from vbl.backends import FakeBackend, FakeRequest
from vbl.errors import CapabilityError, CapacityError
from vbl_policies import run_fixed


@pytest.fixture(scope="module")
def engine(request):
    name = request.config.getoption("--backend")
    backend = (
        FakeBackend() if name == "fake" else make_engine(name, request.config.getoption("--model"))
    )
    with VBLRuntime(backend) as runtime:
        yield name, backend, runtime


def request_for(engine, *, sample=False, eos=False):
    name, backend, _ = engine
    if name == "fake":
        return FakeRequest(length=7 if eos else 512)
    text = (
        "Reply with just the number 2."
        if eos
        else "Explain step by step why 37 times 24 equals 888."
    )
    return GenerationRequest(
        prompt=backend.model_adapter.render(text),
        temperature=0.7 if sample else 0,
        top_p=0.95 if sample else 1,
        seed=42,
        ignore_eos=not eos,
    )


def assert_trajectory(result):
    assert result.prefill_count == 1
    assert result.recomputed_tokens == result.preemptions == 0
    assert result.request_identity and "," not in result.request_identity


def drive(engine, mode, *, sample=False):
    _, _, rt = engine
    rt.create_pool(PoolSpec(mode, 256))
    try:
        rt.add_query(QuerySpec("q", mode, 256), request_for(engine, sample=sample))
        initial = {"oracle": 256, "increase": 64, "decrease": 160, "wait": 16, "hold": 64}[mode]
        expected = {"oracle": 256, "increase": 160, "decrease": 80, "wait": 64, "hold": 64}[mode]
        rt.apply(mode, Grant("q", initial))
        identities = set()
        for index in range(expected):
            if mode == "increase" and index == 48:
                rt.apply(mode, Grant("q", 96))
            if mode == "decrease" and index == 48:
                rt.apply(mode, Reclaim("q", 80))
            if (mode == "wait" and index in (16, 32, 48)) or (mode == "hold" and index == 16):
                if mode == "hold":
                    rt.apply(mode, Hold("q"))
                else:
                    assert rt.snapshot(mode).queries["q"].status == "waiting_budget"
                frozen = rt.result("q")
                for _ in range(3):
                    rt.step()
                    assert rt.result("q") == frozen
                rt.apply(mode, Resume("q") if mode == "hold" else Grant("q", 16))
            rt.step()
            rt.assert_invariants()
            identities.add(rt.result("q").request_identity)
        if mode != "oracle":
            rt.apply(mode, Finish("q"))
        rt.cleanup()
        result = rt.result("q")
        assert_trajectory(result)
        assert len(identities) == 1 and len(result.token_ids) == expected
        assert rt.snapshot(mode).consumed == expected
        return result.token_ids
    finally:
        rt.close_pool(mode)
        rt.release_pool(mode)


def test_continuous_and_segmented(engine):
    _, _, rt = engine
    oracle = drive(engine, "oracle")
    for mode in ("increase", "decrease", "hold", "wait"):
        output = drive(engine, mode)
        assert output == oracle[: len(output)]
    batch = run_fixed(rt, {"q": request_for(engine)}, total_budget=160, hard_cap=256)
    assert batch.queries["q"].token_ids == oracle[:160]
    assert_trajectory(batch.queries["q"])
    assert batch.snapshot.consumed == 160


def test_transfer_matches_same_batch(engine):
    # The reference and transfer run have identical batch shapes at every model step.
    # A single-query reference can differ even with the unpatched engine (see check_batch).
    _, _, rt = engine
    reference = run_fixed(
        rt,
        {q: request_for(engine) for q in ("a", "b")},
        total_budget=256,
        hard_cap=256,
        allocations={"a": 64, "b": 192},
    )
    rt.create_pool(PoolSpec("transfer", 256))
    try:
        for q in ("a", "b"):
            rt.add_query(QuerySpec(q, "transfer", 256), request_for(engine))
        rt.apply("transfer", Grant("a", 128), Grant("b", 128))
        for i in range(192):
            if i == 32:
                rt.apply("transfer", Transfer("a", "b", 64))
            rt.step()
        for q, n in (("a", 64), ("b", 192)):
            assert len(rt.result(q).token_ids) == n
            assert rt.result(q).token_ids == reference.queries[q].token_ids
            assert_trajectory(reference.queries[q])
            assert_trajectory(rt.result(q))
        assert rt.snapshot("transfer").consumed == 256
    finally:
        rt.close_pool("transfer")
        rt.release_pool("transfer")


def test_seeded_wait(engine):
    assert drive(engine, "wait", sample=True) == drive(engine, "oracle", sample=True)[:64]


def test_eos(engine):
    name, _, rt = engine
    result = run_fixed(rt, {"q": request_for(engine, eos=True)}, total_budget=256, hard_cap=256)
    q = result.queries["q"]
    assert_trajectory(q)
    assert q.reason is Reason.EOS
    assert len(q.token_ids) == result.snapshot.consumed
    if name != "fake":
        assert q.token_ids[-1] in engine[1].model_adapter.eos_ids


@pytest.mark.parametrize("fmt", ["gsm8k", "custom"])
def test_dataset_switch(engine, fmt):
    name, backend, rt = engine
    samples = load_samples(fmt)
    assert samples == load_samples("gsm8k")
    if name == "fake":
        requests = {s.id: FakeRequest(length=10) for s in samples}
    else:
        requests = build_requests(backend.model_adapter, samples)
    batch = run_fixed(rt, requests, total_budget=16, hard_cap=32)
    assert batch.allocations == {"demo-1": 8, "demo-2": 8}
    assert batch.snapshot.consumed == sum(len(q.token_ids) for q in batch.queries.values())
    for q in batch.queries.values():
        assert 0 < len(q.token_ids) <= 8
        assert_trajectory(q)


def test_independent_followup_and_constraints(engine):
    name, backend, rt = engine
    a = run_fixed(rt, {"first": request_for(engine)}, total_budget=5, hard_cap=16)
    assert a.snapshot.queries["first"].lifecycle is Lifecycle.TERMINAL
    if name == "fake":
        second = FakeRequest(length=3)
    else:
        adapter = backend.model_adapter
        tokens = adapter.tokenizer.encode(request_for(engine).prompt, add_special_tokens=False)
        prefix = tuple(tokens) + a.queries["first"].token_ids
        ids = prefix + tuple(adapter.tokenizer.encode("\nAnswer: ", add_special_tokens=False))
        constraint = StructuredOutputConstraint("choice", ("42", "43"))
        constrained = GenerationRequest(prompt_token_ids=ids, output_constraint=constraint)
        if name == "transformers":
            with pytest.raises(CapabilityError):
                run_fixed(rt, {"second": constrained}, total_budget=6, hard_cap=8)
            second = GenerationRequest(prompt_token_ids=ids)
        else:
            second = constrained
        assert adapter.prepare(second, 8, backend.capabilities.structured_outputs) == list(ids)
        with pytest.raises(CapacityError):
            run_fixed(
                rt,
                {"long": GenerationRequest(prompt_token_ids=(1,) * 2048)},
                total_budget=1,
                hard_cap=8,
            )
    b = run_fixed(rt, {"second": second}, total_budget=6, hard_cap=8)
    if name == "vllm":
        assert backend.model_adapter.decode(b.queries["second"].token_ids) in ("42", "43")
    assert a.snapshot.consumed == 5
    assert 0 < b.snapshot.consumed <= 6 and a.snapshot.pool_id != b.snapshot.pool_id
    assert not backend._states
    if name == "vllm":
        assert not backend._hooks.permits and not backend._hooks.pending_compute
        assert not backend._scheduler.requests and backend._reserved_blocks == 0
    assert not rt._pools
