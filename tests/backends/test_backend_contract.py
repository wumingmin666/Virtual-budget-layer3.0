"""Identical black-box tests for all adapters; run --backend=vllm/transformers on GPU."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from vbl import (
    GenerationRequest,
    Grant,
    Hold,
    Lifecycle,
    PoolSpec,
    QuerySpec,
    Reclaim,
    Resume,
    VBLRuntime,
)
from vbl.backends import FakeBackend, FakeRequest
from vbl.types import Reason


@pytest.fixture(scope="module")
def adapter_bundle(request):
    name = request.config.getoption("--backend")
    adapter, factory = make_backend(name, request.config.getoption("--model"))
    with VBLRuntime() as runtime:
        runtime.register_backend("backend", adapter)
        yield name, adapter, factory, runtime


def test_zero_credit_hold_wait_and_cancel(adapter_bundle, monkeypatch):
    name, adapter, factory, r = adapter_bundle
    r.create_pool(PoolSpec("p", 80, "backend"))
    try:
        # Head-of-line waiting request must not block a later funded request.
        for qid in ("waiting", "active"):
            r.add_query(QuerySpec(qid, "p", 64), factory("Explain 12 + 31 step by step."))
        r.step("backend")
        assert r.result("waiting").prefill_count == 0
        r.apply("p", Grant("active", 8))
        for _ in range(8):
            r.step("backend")
        assert len(r.result("active").token_ids) == 8
        assert r.result("waiting").prefill_count == 0
        identity = r.result("active").request_identity
        r.apply("p", Hold("active"), Grant("active", 8))
        for _ in range(3):
            r.step("backend")
        assert len(r.result("active").token_ids) == 8
        r.apply("p", Resume("active"))
        for _ in range(8):
            r.step("backend")
        assert len(r.result("active").token_ids) == 16
        assert r.result("active").request_identity == identity
        assert r.result("active").prefill_count == 1
        assert r.result("active").recomputed_tokens == 0
        # Synchronous real-model forward, with a control thread revoking future execution.
        r.apply("p", Grant("active", 8))
        entered, release = threading.Event(), threading.Event()
        original_reserve = r.gate.reserve

        def reserve(qid, requested=1):
            permit = original_reserve(qid, requested)
            if qid == "active":
                entered.set()
                assert release.wait(10)
            return permit

        r.gate.reserve = reserve

        def cancel_after_reservation():
            assert entered.wait(10)
            r.cancel_query("active")
            state = r.snapshot("p").queries["active"]
            assert state.lifecycle is Lifecycle.CLOSING and state.in_flight == 1
            release.set()

        with ThreadPoolExecutor(1) as control:
            future = control.submit(cancel_after_reservation)
            r.step("backend")
            future.result()
        result = r.result("active")
        assert len(result.token_ids) == 17  # the authorized token is accepted, NEVER refunded first
        assert result.reason is Reason.CANCELLED
        r.gate.reserve = original_reserve
        r.apply("p", Grant("waiting", 2))
        r.step("backend")
        r.apply("p", Reclaim("waiting", 1), Hold("waiting"))
        assert len(r.result("waiting").token_ids) == 1
        r.apply("p", Resume("waiting"))
        assert r.snapshot("p").queries["waiting"].status == "waiting_budget"
        r.assert_invariants()
        # Inject an execution failure AFTER reserve and BEFORE token acceptance.
        r.apply("p", Grant("waiting", 1))

        def fail(*args, **kwargs):
            raise RuntimeError("injected execution failure")

        if name == "fake":
            from dataclasses import replace

            state = adapter._states["waiting"]
            state.request = replace(state.request, fail_at=1)
            r.step("backend")
        else:
            if name == "transformers":
                monkeypatch.setattr(adapter.model, "forward", fail)
            else:
                executor = adapter._engine.engine_core.engine_core.model_executor
                monkeypatch.setattr(executor, "execute_model", fail)
            with pytest.raises(RuntimeError, match="injected execution failure"):
                r.step("backend")
            monkeypatch.undo()
            r.cleanup("backend")
        assert r.snapshot("p").queries["waiting"].in_flight == 0
        assert r.result("waiting").reason is Reason.ERROR
        assert len(r.result("waiting").token_ids) == 1
        r.assert_invariants()
    finally:
        r.close_pool("p")
        r.cleanup("backend")
        r.release_pool("p")


def test_round_robin_resumes_same_request(adapter_bundle):
    from vbl.control import Runner
    from vbl_policies import RoundRobinPolicy

    _, _, request, runtime = adapter_bundle
    runtime.create_pool(PoolSpec("rotate", 15, "backend"))
    try:
        for key in ("x", "y"):
            runtime.add_query(QuerySpec(key, "rotate", 16), request("Count to 100."))
        with Runner(runtime, "rotate", RoundRobinPolicy(4, 1)) as runner:
            for _ in range(8):
                runner.step()
            before = [runtime.result(k) for k in "xy"]
            assert [len(row.token_ids) for row in before] == [4, 4]
            runner.run()
        rows = [runtime.result(k) for k in "xy"]
        assert [len(row.token_ids) for row in rows] == [8, 7]
        for first, last in zip(before, rows, strict=True):
            assert first.request_identity == last.request_identity
            assert last.prefill_count == 1
            assert last.preemptions == last.recomputed_tokens == 0
        runtime.assert_invariants()
    finally:
        runtime.close_pool("rotate")
        runtime.cleanup("backend")
        runtime.release_pool("rotate")


def test_fake_exception_refunds():
    from vbl.backends.fake import FakeBackend, FakeRequest

    r = VBLRuntime()
    adapter = FakeBackend()
    r.register_backend("fake", adapter)
    r.create_pool(PoolSpec("p", 8, "fake"))
    r.add_query(QuerySpec("q", "p", 8), FakeRequest(fail_at=1))
    r.apply("p", Grant("q", 8))
    r.step("fake")
    r.step("fake")
    s = r.snapshot("p")
    assert s.consumed == 1 and s.unallocated == 7 and s.in_flight == 0
    assert r.result("q").reason is Reason.ERROR


def make_backend(name, model):
    if name == "fake":
        return FakeBackend(), lambda prompt: FakeRequest(length=512)
    if name == "transformers":
        from vbl.backends.transformers import TransformersBackend

        backend = TransformersBackend(model, max_model_len=2048)
    else:
        from vbl.backends.vllm import VLLMBackend

        backend = VLLMBackend(model, max_model_len=2048)
    return backend, lambda prompt: GenerationRequest(prompt=prompt, ignore_eos=True)
