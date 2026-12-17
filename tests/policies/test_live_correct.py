"""LiveCorrect training, deployment, and observed-prefix decision semantics."""

import json
from dataclasses import replace

import pytest

from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from vbl.errors import CapabilityError
from vbl.models import LAST_HIDDEN, FeatureBatch, FeatureSpec
from vbl_datasets import GSM8KAdapter
from vbl_evaluation import NumericScorer
from vbl_policies import Member, PolicyBatch, build_factory
from vbl_policies.live_correct import LiveCorrectPolicy, LiveCorrectPredictor, prepare_options
from vbl_policies.live_correct.protocol import protocol
from vbl_policies.live_correct.training.collection import sample_batch
from vbl_tasks import NumericTask
from vbl_workflows import ReasoningWorkflow, ScriptedModelAdapter


def test_collection_masks_format_errors_truncation_and_eos_at_cap(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        "".join(json.dumps(dict(id=k, question=k, answer="#### 4")) + "\n" for k in "abcd")
    )
    batch = next(GSM8KAdapter(path, split="train").iter_batches(4))
    # The last trajectory already has a boxed answer, but is still open at the cap.
    scripts = dict(a="?" * 7 + r"\boxed{4}", b=r"\boxed{5}", c="4", d=r"\boxed{4}" + "!" * 15)
    with VBLRuntime(FakeBackend()) as rt:
        flow = ReasoningWorkflow(rt, ScriptedModelAdapter(scripts), NumericTask())
        records = sample_batch(flow, batch, NumericScorer(), 16, 12, 2)
        assert not rt._pools
    assert [[d["seed"] for d in r["draws"]] for r in records] == [
        [12, 16],
        [13, 17],
        [14, 18],
        [15, 19],
    ]
    draws = [r["draws"][0] for r in records]
    assert draws[0]["length"] == 16 and draws[-1]["length"] == 16
    assert [(d["eos"], d["natural_valid"], d["natural_correct"]) for d in draws] == [
        (True, True, True),
        (True, True, False),
        (True, False, None),
        (False, None, None),
    ]
    assert draws[-1]["resolution_status"] == "censored"


def test_masked_nll_includes_only_observed_outcomes():
    t = pytest.importorskip("torch")
    from vbl_policies.live_correct.training.labels import nll

    # Two windows, then two validity logits and one conditional correctness logit.
    logits = t.zeros(4, 5, requires_grad=True)
    loss = nll(
        logits,
        t.tensor([1, 32, 32, 32]),
        t.tensor([True, True, True, False]),
        t.tensor([False, True, True, False]),
        t.tensor([False, False, True, False]),
        16,
    )
    loss.backward()
    assert t.equal(
        logits.grad * 8,
        t.tensor([[-1, 0, 1, 0, 0], [1, -1, 0, -1, 1], [1, -1, 0, -1, -1], [1, 1, 0, 0, 0]]),
    )
    # A minibatch may contain no EOS and hence no supervised validity or correctness.
    empty = t.zeros(1, 5, requires_grad=True)
    loss = nll(empty, t.tensor([16]), *[t.tensor([False])] * 3, 16)
    loss.backward()
    assert t.equal(empty.grad, t.tensor([[0.5, 0.0, 0.0, 0.0, 0.0]]))


def test_head_probabilities_do_not_reuse_invalid_eos():
    t = pytest.importorskip("torch")
    from vbl_policies.live_correct.predictor.model import head, probabilities

    net = head(1536, 16, 128, 0.1)
    assert sum(p.numel() for p in net.parameters()) == 200993
    assert net(t.ones(2, 1536)).shape == (2, 33)
    p = t.tensor([[0.1, 0.2, 0.5, 0.6, 0.2, 0.4, 0.7, 0.9, 0.8]])
    q, _, _, valid, curve = probabilities(t.logit(p))
    assert curve[0].tolist() == pytest.approx([0.016, 0.0736, 0.2752, 0.43072])
    assert t.all(curve <= valid) and t.all(valid <= 1 - (1 - q).cumprod(-1) + 1e-6)
    assert probabilities(t.tensor([[100.0, 100.0, -100.0, 100.0, 100.0]]))[-1].sum() == 0


def test_protocol_and_runtime_guards(monkeypatch, tmp_path):
    cfg = dict(
        model=dict(backend="vllm", dtype="bfloat16"),
        task={},
        evaluation={"strict": False},
        workflow=dict(reasoning_hard_cap=256, reasoning_sampling={}, answer_budget=16),
    )
    meta = dict(hard_cap=256, model_sha256="a", forecast_protocol=protocol(cfg))
    cfg["workflow"].update(reasoning_hard_cap=128, answer_budget=8)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    assert prepare_options(cfg, meta, None, "a", {}, None) == {"model_sha256": "a"}
    with pytest.raises(ValueError, match="fingerprint"):
        prepare_options(cfg, meta, None, "b", {}, None)
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER")
    with pytest.raises(CapabilityError):
        prepare_options(cfg, meta, None, "a", {}, None)
    cfg["evaluation"]["strict"] = True
    with pytest.raises(ValueError, match="scoring"):
        prepare_options(cfg, meta, None, "a", {}, None)
    path = tmp_path / "predictor.json"
    path.write_text(
        json.dumps(
            dict(
                metadata=dict(method_id="live_correct"),
                model=dict(owner="live_correct", schema=1, layers={}),
            )
        )
    )
    with pytest.raises(ValueError, match="schema"):
        LiveCorrectPredictor(path, "a")


def test_training_selects_reproducible_head_and_loads_without_encoder(tmp_path):
    t = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vbl_policies.common.prefix_states import Prefixes
    from vbl_policies.live_correct.training.labels import annotate
    from vbl_policies.live_correct.training.trainer import binary_metrics, train

    d = Prefixes(
        t.ones(4, 3, dtype=t.bfloat16),
        t.tensor([0, 0, 0, 4]),
        t.tensor([1, 3, 8, 4]),
        t.tensor([True, True, False, False]),
    )
    draws = [
        dict(length=1, eos=True, natural_valid=True, natural_correct=True),
        dict(length=3, eos=True, natural_valid=True, natural_correct=False),
        dict(length=8, eos=False, natural_valid=None, natural_correct=None),
    ]
    data = annotate(d, [dict(draws=draws)], 4)
    assert data.correct.tolist() == [True, False, False, False]
    draws[2]["natural_correct"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        annotate(d, [dict(draws=draws)], 4)
    params = dict(
        seeds=[0, 1], batch_size=2, learning_rate=0.001, weight_decay=0.01, epochs=3, patience=1
    )
    meta = dict(
        method_id="live_correct",
        model_sha256="sha",
        interval=4,
        hard_cap=8,
        representation=LAST_HIDDEN,
        fit=dict(network=dict(hidden_dim=4, dropout=0.5), training=params),
    )
    spec, report = train(tmp_path, dict(train=data, selection=data), meta)
    winner = report["selected"]
    assert winner == min(report["candidates"], key=lambda r: (r["brier"], r["nll"]))
    for key in ("brier", "nll"):
        assert winner[key] == report["calibration"][key]
    assert report["supervision"]["train"]["trajectories"]["wrong"] == 1
    assert binary_metrics(t.ones(3), t.tensor([0, 1, 1]))["auroc"] == 0.5
    assert binary_metrics(t.ones(3), t.ones(3))["auroc"] is None
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(dict(metadata=meta, model=spec)))
    factory = build_factory("live_correct", checkpoint=path, model_sha256="sha", quantum=4)
    assert factory.capacity == 8
    model = factory.model
    row = model.predict(d.states)[0]
    assert 0 <= row.curve[0] <= row.curve[1] <= 1 and set(row.components) == {"q", "v", "c"}
    with pytest.raises(ValueError, match="fingerprint"):
        LiveCorrectPredictor(path, "other")
    with pytest.raises(ValueError, match="hidden"):
        model.predict(d.states.float())
    (tmp_path / spec["weights"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="weights changed"):
        LiveCorrectPredictor(path, "sha")


def test_replay_stops_at_first_eos_and_uses_recycled_budget():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from tools.policies.live_correct.replay import simulate

    draws = [
        dict(length=10, eos=True, natural_valid=False, natural_correct=None),
        dict(length=20, eos=True, natural_valid=True, natural_correct=True),
    ]
    forecasts = [[[0.9, 0.9]], [[0.4, 0.8], [0.99, 0.99]]]
    result = simulate(draws, forecasts, 32, 16, 24, 1, 16)
    assert result == dict(questions=2, eos=2, valid=1, correct=1, spent=30, rounds=3)
    # With only 32 total tokens, the remaining six after two slices cannot fund another window.
    result = simulate(draws, forecasts, 32, 16, 16, 1, 16)
    assert result["spent"] == 26 and result["eos"] == 1 and result["correct"] == 0


def test_inference_uses_committed_positions_and_correctness_for_ranking():
    torch = pytest.importorskip("torch")
    from vbl_policies.live_correct.predictor.model import probabilities

    # A is more likely to end than B, but B wins by natural correct completion.
    values = torch.tensor([[0.8, 0.5, 0.8, 0.5, 0.1], [0.4, 0.5, 0.8, 0.5, 0.9]])
    net = object.__new__(LiveCorrectPredictor)
    net.model = torch.nn.Identity()
    net.width, net.interval, net.cap = 5, 16, 32
    logits = torch.logit(values).to(torch.bfloat16)

    class Backend(FakeBackend):
        def observe(self, rows):
            assert all(row.expected_consumed == 0 for row in rows)
            return FeatureBatch(rows, (0, 1), logits)

    backend = Backend()
    backend.capabilities = replace(backend.capabilities, model_features=(FeatureSpec(5),))
    members = (Member("a", "a", 32, (1,)), Member("b", "b", 32, (2, 3)))
    policy = LiveCorrectPolicy(net).prepare(PolicyBatch(members, 16, 1024)).policy
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("p", 16))
        for m in members:
            rt.add_query(QuerySpec(m.query_id, "p", 32), FakeRequest(32))
        with Runner(rt, "p", policy) as runner:
            runner.run()
            info = runner.history[0]["diagnostics"]
        assert info["grants"] == {"b": 16}
        assert info["positions"] == {"a": 0, "b": 1}
        assert info["components"]["a"]["c"] < info["components"]["b"]["c"]
        assert info["curves"]["b"] == pytest.approx(probabilities(logits.float())[-1][1].tolist())
