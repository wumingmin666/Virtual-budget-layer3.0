"""LiveGain private labels, protocol, masked training and CPU deployment."""

import json
import math

import pytest

from vbl.errors import CapabilityError
from vbl.models import LAST_HIDDEN
from vbl_policies import build_factory
from vbl_policies.live_gain import LiveGainPredictor, prepare_options
from vbl_policies.live_gain.protocol import protocol
from vbl_policies.live_gain.training import collection_spec


def test_protocol_binds_answering_but_not_hard_cap(monkeypatch, tmp_path):
    flow = dict(
        reasoning_hard_cap=256,
        reasoning_sampling=dict(ignore_eos=False),
        answer_budget=dict(mode="guaranteed", max_tokens=16),
        answer_sampling=dict(temperature=0),
        finalize_on_policy_finish=True,
    )
    cfg = dict(task={}, workflow=flow, evaluation={}, model=dict(dtype="bfloat16", backend="vllm"))
    params = dict(feature=LAST_HIDDEN, samples_per_question=20)
    index = {"validation": {"ids": ["a", "b"]}}
    spec = collection_spec(cfg, params, index)
    assert spec["forecast_protocol"] == protocol(cfg)
    meta = dict(**spec, hard_cap=256, model_sha256="sha")
    flow["reasoning_hard_cap"] = 192
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    with pytest.raises(CapabilityError):
        prepare_options(cfg, meta, None, "sha", {}, None)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    assert prepare_options(cfg, meta, None, "sha", {}, None) == {"model_sha256": "sha"}
    flow["reasoning_hard_cap"] = 272
    with pytest.raises(ValueError, match="coverage"):
        prepare_options(cfg, meta, None, "sha", {}, None)
    flow["reasoning_hard_cap"] = 256
    flow["answer_budget"]["max_tokens"] = 8
    with pytest.raises(ValueError, match="protocol"):
        prepare_options(cfg, meta, None, "sha", {}, None)
    flow["finalize_on_policy_finish"] = False
    with pytest.raises(ValueError, match="policy stop"):
        collection_spec(cfg, params, index)
    path = tmp_path / "predictor.json"
    path.write_text(
        json.dumps(
            dict(
                metadata=dict(method_id="live_gain"),
                model=dict(owner="live_gain", schema=1, layers={}),
            )
        )
    )
    with pytest.raises(ValueError, match="schema"):
        LiveGainPredictor(path, "sha")


def test_paired_loss_mask_and_single_remaining_window():
    t = pytest.importorskip("torch")
    from vbl_policies.live_gain.training.labels import losses

    y = t.tensor([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, -1.0, -1.0]])
    logits = t.zeros_like(y, requires_grad=True)
    bce, gain = losses(logits, y)
    assert bce.item() == pytest.approx(math.log(2))
    assert gain.item() == pytest.approx((0.75 + 1) / 2)
    (bce + gain).backward()
    assert logits.grad[1, 2:].tolist() == [0.0, 0.0]
    assert logits.grad[0, 0] > 0 and logits.grad[1, 0] < 0
    assert logits.grad[0, 1] < 0 and logits.grad[1, 1] > 0


def test_trajectory_alignment_selection_and_inference(tmp_path):
    t = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vbl_policies.common.prefix_states import Prefixes, examples
    from vbl_policies.live_gain.training.labels import annotate
    from vbl_policies.live_gain.training.trainer import train

    meta = dict(
        method_id="live_gain",
        model_sha256="sha",
        representation=LAST_HIDDEN,
        hard_cap=256,
        interval=16,
        samples_per_question=2,
        answer_cap=16,
        fit=dict(
            network=dict(hidden_dim=8, dropout=0.25),
            training=dict(
                seeds=[0, 1],
                learning_rate=0.001,
                weight_decay=0.01,
                batch_size=8,
                patience=1,
                epochs=3,
                gain_weight=1.0,
            ),
        ),
    )
    draws = [
        dict(
            tokens=[5] * n,
            length=n,
            seed=n,
            eos=n < 256,
            success=y,
            answer_tokens=[2] * 17,
            sources=["forced"] * 17,
        )
        for n, y in [(21, [0, 1] + [0] * 15), (256, [0, 1] * 8 + [0])]
    ]
    rows = [dict(prompt=[1], draws=draws)]
    _, age, remaining, eos = examples(rows, meta)
    features = Prefixes(t.ones(18, 3, dtype=t.bfloat16), age, remaining, eos)
    d = annotate(features, rows, meta)
    assert d.targets[1].tolist() == [1] + [0] * 15 + [-1]
    assert d.targets[2].tolist() == draws[1]["success"]
    assert d.targets[-1].tolist() == [1, 0] + [-1] * 15
    draws[0]["success"][-1] = 1
    with pytest.raises(ValueError, match="identical"):
        annotate(features, rows, meta)
    draws[0]["success"][-1] = 0
    spec, report = train(tmp_path, dict(train=d, selection=d), meta)
    for r in [report, report["bce_only"]]:
        assert r["selected"] == min(r["candidates"], key=lambda x: (x["gain_mse"], x["bce"]))
        for key in ("gain_mse", "bce"):
            assert r["selected"][key] == r["calibration"][key]
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(dict(metadata=meta, model=spec)))
    factory = build_factory("live_gain", checkpoint=path, model_sha256="sha")
    assert (factory.quantum, factory.capacity) == (16, 8)
    pred = factory.model.predict(d.states)
    assert len(pred) == 18 and all(len(row) == 17 and all(0 <= x <= 1 for x in row) for row in pred)
    with pytest.raises(ValueError, match="hidden states"):
        factory.model.predict(d.states.float())
    with pytest.raises(ValueError, match="fingerprint"):
        LiveGainPredictor(path, "wrong")
    (tmp_path / "head.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="weights changed"):
        LiveGainPredictor(path, "sha")


def test_replay_charges_actual_eos_and_scores_only_the_selected_endpoint():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from tools.policies.live_gain.replay import simulate

    draws = [
        dict(
            length=10,
            eos=True,
            success=[0, 1, 1],
            sources=["forced", "natural", "natural"],
            answer_tokens=[4, 0, 0],
        ),
        dict(
            length=32, eos=False, success=[1, 0, 1], sources=["forced"] * 3, answer_tokens=[3, 2, 1]
        ),
    ]
    curves = [[[0, 0.9, 0.9]], [[0.4, 0.7, 0.8], [0.4, 0.7]]]
    result = simulate(draws, curves, 32, 16, 16, 1, 16)
    assert result["spent"] == 26 and result["correct"] == 1
    assert result["improved"] == result["harmed"] == 1 and result["answer_tokens"] == 2
    # No profitable option leaves the current answer at its zero-consumption endpoint.
    result = simulate(draws, [[[1, 0, 0]], [[1, 0, 0]]], 32, 16, 16, 1, 16)
    assert result["zero"] == 2 and result["correct"] == 1 and result["answer_tokens"] == 7
    assert result["no_positive_gain"] == 1
    with pytest.raises(ValueError, match="grid"):
        simulate(draws, curves, 32, 16, 16, 1, 17)
