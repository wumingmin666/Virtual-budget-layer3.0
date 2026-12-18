import json
from types import SimpleNamespace

import pytest

from vbl.models import LAST_HIDDEN, FeatureSpec
from vbl_policies.live_finish import LiveFinishPredictor, prepare_options
from vbl_policies.live_finish.protocol import protocol


def test_protocol_excludes_budget_and_runner_environment(monkeypatch):
    cfg = dict(
        model=dict(backend="vllm", dtype="bfloat16"),
        task={"prompt": "X"},
        workflow=dict(reasoning_sampling={"temperature": 0.7}, reasoning_hard_cap=256),
    )
    meta = dict(hard_cap=256, model_sha256="sha", forecast_protocol=protocol(cfg))
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    cfg["workflow"]["reasoning_hard_cap"] = 128
    assert prepare_options(cfg, meta, None, "sha", {}, None) == {"model_sha256": "sha"}
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_options(cfg, meta, None, "other", {}, None)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    assert prepare_options(cfg, meta, None, "sha", {}, None) == {"model_sha256": "sha"}
    cfg["workflow"]["reasoning_sampling"]["temperature"] = 1
    with pytest.raises(ValueError, match="sampling"):
        prepare_options(cfg, meta, None, None, {}, None)


def test_boundary_order_and_right_censoring():
    pytest.importorskip("torch")
    from vbl_policies.common.prefix_states import boundaries, examples

    class Backbone:
        device = "cpu"
        config = SimpleNamespace(text_config={"n_embd": 1})

        def __call__(self, input_ids, attention_mask, use_cache):
            assert not use_cache
            return SimpleNamespace(
                last_hidden_state=(input_ids * attention_mask).cumsum(1)[:, :, None]
            )

    draws = [
        dict(tokens=[2] * 4, length=4, eos=True, seed=1),
        dict(tokens=[3] * 8, length=8, eos=False, seed=2),
    ]
    rows = [dict(prompt=[5, 4], draws=draws)]
    meta = dict(interval=4, hard_cap=8, samples_per_question=2)
    paths, age, remaining, eos = examples(rows, meta)
    assert age.tolist() == [0, 0, 4] and remaining.tolist() == [4, 8, 4]
    assert eos.tolist() == [True, False, False]
    assert boundaries(Backbone(), paths, 4).tolist() == [[9], [9], [21]]
    draws[0]["eos"] = False
    with pytest.raises(ValueError, match="incomplete"):
        examples(rows, meta)


def test_masked_likelihood_and_calibration():
    torch = pytest.importorskip("torch")
    from vbl_policies.common.prefix_states import Prefixes
    from vbl_policies.live_finish.predictor.model import cdf
    from vbl_policies.live_finish.training.trainer import evaluate, nll

    assert cdf(torch.logit(torch.tensor([0.2, 0.5]))).tolist() == pytest.approx([0.2, 0.6])
    logits = torch.zeros(3, 4, requires_grad=True)
    loss = nll(logits, torch.tensor([38, 64, 64]), torch.tensor([True, True, False]), 16)
    loss.backward()
    assert torch.allclose(
        logits.grad * 6, torch.tensor([[1, 1, -1, 0], [1, 1, 1, -1], [1, 1, 1, 1.0]])
    )
    # First prefix ended in window 1. All its later observable CDF endpoints are one.
    data = Prefixes(
        torch.zeros(2, 2), torch.tensor([0, 16]), torch.tensor([7, 16]), torch.tensor([True, False])
    )
    report = evaluate(torch.nn.Identity(), data, 32, 16, 2, details=True)
    assert report["brier"] == pytest.approx(((0.25 + 0.0625) / 2 + 0.25) / 2)
    assert len(report["by_age_horizon"]) == 3


def test_train_and_deploy_without_backbone(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vbl_policies.common.prefix_states import Prefixes
    from vbl_policies.live_finish.training.trainer import train

    features = torch.ones(3, 4, dtype=torch.bfloat16)
    data = Prefixes(
        features,
        torch.tensor([0, 0, 4]),
        torch.tensor([6, 8, 4]),
        torch.tensor([True, False, False]),
    )
    params = dict(
        seeds=[0, 1], batch_size=3, learning_rate=0.001, weight_decay=0.01, epochs=2, patience=1
    )
    meta = dict(
        method_id="live_finish",
        model_sha256="sha",
        feature_spec=FeatureSpec(4).identity(),
        hard_cap=8,
        interval=4,
        representation=LAST_HIDDEN,
        fit=dict(network=dict(hidden_dim=4, dropout=0.1), training=params),
    )
    spec, report = train(tmp_path, {"train": data, "selection": data}, meta)
    assert len(report["candidates"]) == 2 and report["selected"] == min(
        report["candidates"], key=lambda r: (r["brier"], r["nll"])
    )
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(dict(metadata=meta, model=spec)))
    from vbl_policies import build_factory

    with pytest.raises(ValueError, match="fingerprint"):
        LiveFinishPredictor(path, "wrong")
    with pytest.raises(ValueError, match="fingerprint"):
        build_factory("live_finish", checkpoint=path, model_sha256="wrong")
    model = LiveFinishPredictor(path, "sha")
    first, last = model.predict(features)[0]
    assert 0 <= first <= last <= 1
    with pytest.raises(ValueError, match="hidden"):
        model.predict(features.float())
    (tmp_path / spec["weights"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights changed"):
        LiveFinishPredictor(path, "sha")
    spec["schema"] = 1
    path.write_text(json.dumps(dict(metadata=meta, model=spec)))
    with pytest.raises(ValueError, match="schema"):
        LiveFinishPredictor(path, "sha")
