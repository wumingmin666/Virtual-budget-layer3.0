import pytest

from vbl import PlanResult, PlanStatus, VBLRuntime
from vbl.backends import FakeBackend
from vbl.errors import CapabilityError, ValidationError
from vbl_policies.greedy_finish import Factory
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import ReasoningWorkflow, ScriptedModelAdapter


class Completion:
    interval = 4
    cap = 16
    calls = 0

    def batch_cdf(self, states, caps):
        assert len(states) == 2 and caps == [16, 16]
        self.calls += 1
        return [(0.6, 0.7, 0.8, 0.9), (0.1, 0.25, 0.35, 0.45)]


def run(rt, factory):
    workflow = ReasoningWorkflow(
        rt,
        ScriptedModelAdapter({"a": "!" * 20, "bb": "?" * 20}),
        NumericTask(),
        reasoning_policy_factory=factory,
    )
    inputs = [TaskInput(k, {"question": k}) for k in ("a", "bb")]
    return workflow.run(inputs, reasoning_budget=20, reasoning_hard_cap=16)


def test_initial_forecast_survives_conflict_and_renewal(initial_backend, monkeypatch):
    model = Completion()
    factory = Factory(model, 4, 1)
    backend = initial_backend(["a", "bb"])
    with VBLRuntime(backend) as rt:
        apply = rt.apply_plan

        def conflict(plan):
            monkeypatch.setattr(rt, "apply_plan", apply)
            return PlanResult(plan.plan_id, PlanStatus.CONFLICT, 0, 0)

        monkeypatch.setattr(rt, "apply_plan", conflict)
        for count in (1, 2):
            result = run(rt, factory)
            assert len(backend.reads) == model.calls == count
            assert result.reasoning.consumed == 20
            stats = result.reasoning.diagnostics
            assert stats["prediction_calls"] == stats["observation_calls"] == 1
            assert stats["conflicts"] == int(count == 1)
            assert all(r.allocation is None for r in result.reasoning.rows.values())
            assert sum(r.grant_count for r in result.reasoning.rows.values()) == 5


def test_rejects_unsupported_or_shifted_features_before_output(initial_backend):
    model = Completion()
    backend = initial_backend(["a", "bb"])
    backend.offset = -1
    for b, error in [(FakeBackend(), CapabilityError), (backend, ValidationError)]:
        with VBLRuntime(b) as rt, pytest.raises(error):
            run(rt, Factory(model, 4, 1))
        assert model.calls == 0 and b.step_calls == 0 and not b._states


@pytest.mark.parametrize("method", ["greedy_finish", "knapsack_finish", "greedy_gain"])
def test_experiment_rejects_wrong_source_before_execution(method, monkeypatch, tmp_path):
    from importlib import import_module

    from vbl_policies.registry import prepare_options

    cfg = dict(
        model=dict(backend="vllm", dtype="bfloat16"),
        task={},
        evaluation={},
        workflow=dict(reasoning_sampling={}, reasoning_hard_cap=16),
        reasoning_budgets_per_query=[16],
    )
    protocol = import_module(f"vbl_policies.{method}.protocol").protocol
    meta = dict(
        method_id=method,
        interval=16,
        hard_cap=32,
        model_sha256="a",
        forecast_protocol=protocol(cfg),
    )
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_options(method, cfg, meta, tmp_path, "other", {}, None)
    assert prepare_options(method, cfg, meta, tmp_path, "a", {}, None) == {"model_sha256": "a"}
    cfg["task"] = {"template": "different"}
    with pytest.raises(ValueError, match="protocol"):
        prepare_options(method, cfg, meta, tmp_path, "a", {}, None)


def test_deferred_plan_conflict_only_archives_accepted_quotas(initial_backend, monkeypatch):
    from vbl_policies.knapsack_finish import KnapsackFinishPolicy

    class Changed(Completion):
        def batch_cdf(self, states, caps):
            values = super().batch_cdf(states, caps)
            return values if self.calls == 1 else values[::-1]

    model = Changed()
    backend = initial_backend(["a", "bb"])
    with VBLRuntime(backend) as rt:
        apply = rt.apply_plan

        def conflict(plan):
            monkeypatch.setattr(rt, "apply_plan", apply)
            return PlanResult(plan.plan_id, PlanStatus.CONFLICT, 0, 0)

        monkeypatch.setattr(rt, "apply_plan", conflict)
        result = run(rt, KnapsackFinishPolicy(model))
        diag = result.reasoning.diagnostics
        assert model.calls == diag["prediction_calls"] == diag["observation_calls"] == 2
        assert diag["conflicts"] == 1
        rows = list(result.reasoning.rows.values())
        assert [r.allocation for r in rows] == [16, 4]
        assert all(r.granted == r.allocation and r.grant_count == 1 for r in rows)


@pytest.mark.parametrize("case", ["width", "prefix", "recovery", "dtype"])
def test_capability_failure_before_observation_or_generation(initial_backend, case):
    from dataclasses import replace

    from vbl.models import FeatureSpec
    from vbl_policies.live_finish import LiveFinishPolicy

    backend = initial_backend(["a", "bb"])
    model = Completion()
    model.width = 2
    spec = FeatureSpec(2)
    if case == "prefix":
        spec = replace(spec, boundaries=("prompt_end",))
    if case == "width":
        spec = FeatureSpec(3)
    if case == "dtype":
        spec = FeatureSpec(2, name="other", dtype="float32")
    backend.capabilities = replace(
        backend.capabilities, model_features=(spec,), sample_recovery=case != "recovery"
    )
    factory = LiveFinishPolicy(model, 4, 1)
    with VBLRuntime(backend) as runtime:
        with pytest.raises(CapabilityError):
            run(runtime, factory)
        runtime.assert_invariants()
        assert not runtime._pools and not backend._states
        assert not backend.reads and not backend.step_calls and not model.calls


def test_initial_policy_needs_only_prompt_end(initial_backend):
    from dataclasses import replace

    from vbl.models import FeatureSpec

    backend = initial_backend(["a", "bb"])
    backend.capabilities = replace(
        backend.capabilities, model_features=(FeatureSpec(2, boundaries=("prompt_end",)),)
    )
    model = Completion()
    with VBLRuntime(backend) as runtime:
        run(runtime, Factory(model, 4, 1))
        assert model.calls == 1
