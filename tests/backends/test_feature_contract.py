"""Capability checks must not load a model or require GPU dependencies."""

import pytest

from vbl.backends.base import BackendCapabilities
from vbl.errors import ValidationError
from vbl.models import LAST_HIDDEN, FeatureRequest, FeatureSpec


@pytest.mark.parametrize("width", [64, 768, 1536, 2048, 3584, 4096])
def test_feature_identity_has_no_model_or_runner_dependency(width):
    spec = FeatureSpec(width)
    assert spec.identity() == dict(name=LAST_HIDDEN, width=width, dtype="bfloat16")
    assert spec.identity() == FeatureSpec(width, boundaries=("prompt_end",)).identity()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"width": True},
        {"width": 2, "dtype": "float32"},
        {"width": 2, "boundaries": ()},
        {"width": 2, "boundaries": ("wrong",)},
    ],
)
def test_invalid_contract(kwargs):
    with pytest.raises(ValidationError):
        FeatureSpec(**kwargs)


def test_generation_observation_and_recovery_are_distinct():
    initial = FeatureRequest("q", 0)
    prefix = FeatureRequest("q", 1)
    ordinary = BackendCapabilities()
    assert ordinary.step_level_control and ordinary.sampling and not ordinary.sample_recovery
    assert not ordinary.supports_observation(initial)
    for boundary, yes, no in (
        ("prompt_end", initial, prefix),
        ("committed_prefix", prefix, initial),
    ):
        caps = BackendCapabilities(model_features=(FeatureSpec(64, boundaries=(boundary,)),))
        assert caps.supports_observation(yes)
        assert not caps.supports_observation(no) and not caps.sample_recovery
        assert not caps.supports_observation(FeatureRequest("q", 0, "unknown"))


@pytest.mark.parametrize("width", [64, 768, 1536, 2048, 3584, 4096])
def test_vllm_declares_only_confirmed_capabilities(monkeypatch, width):
    from types import SimpleNamespace as NS

    from vbl.backends import vllm
    from vbl.backends.vllm_features import observation_support

    monkeypatch.setattr(vllm, "ModelAdapter", lambda *_: NS(metadata=NS(hidden_size=width)))
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    backend = vllm.VLLMBackend("any-local-causal-model")
    assert backend.feature_candidate == FeatureSpec(width)
    assert not backend.capabilities.model_features
    runner = NS(
        model=NS(compute_logits=lambda x: x),
        get_supported_tasks=lambda: ("generate",),
        dtype="torch.bfloat16",
        model_config=NS(get_hidden_size=lambda: width),
    )
    scheduler = NS(use_v2_model_runner=False, parallel_config=NS(world_size=1))
    core = NS(
        scheduler=scheduler, model_executor=NS(driver_worker=NS(worker=NS(model_runner=runner)))
    )
    patch = NS(vbl_observe=False, vbl_samples=None)

    def probe():
        return observation_support(backend.feature_candidate, core, patch)

    assert probe() == ((FeatureSpec(width),), None)
    for obj, key, bad in [
        (runner.model, "compute_logits", None),
        (runner, "model", None),
        (runner, "model_config", None),
        (runner, "dtype", "torch.float16"),
        (runner.model_config, "get_hidden_size", lambda: width + 1),
        (runner, "get_supported_tasks", lambda: ("pooling",)),
        (scheduler, "use_v2_model_runner", True),
        (scheduler.parallel_config, "world_size", 2),
        (core.model_executor, "driver_worker", None),
    ]:
        with monkeypatch.context() as m:
            m.setattr(obj, key, bad)
            assert not probe()[0] and probe()[1]
    del patch.vbl_samples
    assert not probe()[0]
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    ordinary = vllm.VLLMBackend("any")
    assert not ordinary.feature_candidate and ordinary.capabilities.step_level_control


def test_invalid_feature_row_is_rejected_before_recovery():
    from types import SimpleNamespace

    from vbl.backends.vllm_features import Boundaries
    from vbl.errors import CapabilityError

    torch = pytest.importorskip("torch")
    hooks = Boundaries()
    hooks.observing = {"id"}
    request = SimpleNamespace(
        request_id="id",
        num_prompt_tokens=4,
        num_tokens=5,
        num_output_tokens=1,
        num_computed_tokens=5,
        num_in_flight_tokens=0,
        vbl_query_id="q",
    )
    for state in (torch.zeros(8), torch.zeros(9, dtype=torch.bfloat16)):
        hooks.confirm(request, 5, state)
        with pytest.raises(CapabilityError, match="width"):
            hooks.view((FeatureRequest("q", 1),), ["id"], FeatureSpec(8), 0, 1)
    request.num_prompt_tokens = 5
    with pytest.raises(RuntimeError, match="prefix"):
        hooks.confirm(request, 5, state)
