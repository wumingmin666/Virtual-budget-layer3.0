import json
from dataclasses import replace

import pytest

from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from vbl.errors import ValidationError
from vbl_datasets import GSM8KAdapter
from vbl_evaluation import NumericScorer
from vbl_policies import Member, PolicyBatch, build_factory
from vbl_policies.greedy_gain import GreedyGainPolicy, allocate, prepare_options
from vbl_policies.greedy_gain.protocol import protocol
from vbl_policies.greedy_gain.training.collection import sample_batch
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def test_cross_window_cost_and_boundary():
    curves = {"A": (1, 0.6, 0.55, 0.9), "B": (0, 0.4, 0.5, 0.56)}
    assert allocate(curves, 64, 16) == {"A": 48, "B": 16}
    assert allocate(curves, 63, 16) == {"A": 16, "B": 32}
    assert allocate({"A": (0, 0.5, 0.4, 0.5)}, 48, 16) == {"A": 16}
    with pytest.raises(ValueError):
        allocate({"A": (0, 0.5, float("nan"))}, 48, 16)


def test_batch_predict_once_and_no_replan(initial_backend):
    class Model:
        calls = 0
        interval = 16
        cap = 48

        def batch_success(self, states, caps):
            self.calls += 1
            assert len(states) == 2 and all(states)
            return [(0, 0.6, 0.55, 0.9), (0, 0.4, 0.5, 0.56)]

    model = Model()
    policy = GreedyGainPolicy(model)
    backend = initial_backend("AB")
    with VBLRuntime(backend) as rt:
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter({"A": "?" * 10, "B": "?" * 60}),
            NumericTask(),
            reasoning_policy_factory=policy,
        )
        result = wf.run(
            [TaskInput(i, {"question": i}) for i in "AB"],
            reasoning_budget=64,
            reasoning_hard_cap=48,
        )
        assert model.calls == len(backend.reads) == 1
        assert result.reasoning.diagnostics["prediction_calls"] == 1
        assert [r.grant_count for r in result.reasoning.rows.values()] == [1, 1]
        assert [r.allocation for r in result.reasoning.rows.values()] == [48, 16]
        assert result.reasoning.consumed == 26
        assert result.reasoning.method_id == "greedy_gain"
    # Partial final windows are unreachable even when the budget covers both hard caps.
    backend = initial_backend("AB")
    members = tuple(
        Member(key, key, cap, (1,) * length)
        for key, cap, length in zip("AB", (31, 32), backend.lengths, strict=True)
    )
    batch = PolicyBatch(members, 64, 1024)
    prepared = policy.prepare(batch)
    assert prepared.allocations is None and prepared.committed_allocations() is None

    with pytest.raises(ValueError, match="initial budget"):
        policy.prepare(replace(batch, budget=31))
    with pytest.raises(ValidationError, match="coverage"):
        policy.prepare(replace(batch, members=(Member("a", "q", 15, (1,)),)))
    assert model.calls == 1
    with VBLRuntime(backend) as rt:
        rt.create_pool(PoolSpec("pool", batch.budget))
        for member in members:
            rt.add_query(QuerySpec(member.query_id, "pool", member.hard_cap), FakeRequest(50))
        with Runner(rt, "pool", prepared.policy) as runner:
            runner.run()
        assert prepared.committed_allocations() == {"A": 16, "B": 32}
        assert rt.snapshot("pool").consumed == 48
        assert model.calls == 2 and len(backend.reads) == 1
        rt.assert_invariants()


def test_exact_paired_labels_and_reuse(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        '{"id":"A","question":"a","answer":"#### 4"}\n{"id":"B","question":"b","answer":"#### 5"}\n'
    )
    batch = next(GSM8KAdapter(path, split="train").iter_batches(2))
    with VBLRuntime(FakeBackend()) as rt:
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter({"A": r"\boxed{8}", "B": "?" * 5}, {"A": "4", "B": "5"}),
            NumericTask(),
            answer_budget=AnswerBudget.guaranteed(4),
        )
        a, b = sample_batch(wf, batch, NumericScorer(), 16, 4, 37, 2)
        assert [d["seed"] for d in a["draws"]] == [37, 39]
        assert [d["seed"] for d in b["draws"]] == [38, 40]
        assert [d["requests"] for d in b["draws"]] == [3, 2]
        for d in a["draws"]:
            assert d["success"] == [1, 1, 1, 0, 0]
            assert d["sources"] == ["forced"] * 3 + ["natural"] * 2
            assert d["answer_tokens"] == [1, 1, 1, 0, 0]
        assert not rt._pools


def test_paired_loss():
    torch = pytest.importorskip("torch")
    from vbl_policies.greedy_gain.training.trainer import losses

    y = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    parts = losses(torch.zeros_like(y), y)
    assert parts["adjacent_mse"] == 1 and parts["long_mse"] == 0 and parts["delta_mse"] == 0.5
    y[:, 0] = 0.5
    assert losses(torch.zeros_like(y), y)["delta_mse"] == 0.5


def test_training_owner_holdout_and_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from vbl_policies.greedy_gain.training.trainer import fit_hidden

    class Encoder:
        model_sha256 = "sha"

        def __call__(self, prompts):
            return torch.tensor(prompts, dtype=torch.bfloat16)

    def question(i):
        return dict(
            sample_id=str(i),
            prompt=[1, i],
            draws=[
                dict(
                    seed=i,
                    length=48,
                    eos=False,
                    success=[0, 1, 0, i % 2],
                    answer_tokens=[0] * 4,
                    sources=["natural"] * 4,
                )
            ],
        )

    meta = dict(
        method_id="greedy_gain",
        model_sha256="sha",
        forecast_protocol="flow",
        representation="last_hidden_state",
        interval=16,
        hard_cap=48,
        answer_cap=4,
        samples_per_question=1,
        partition=dict(selection=["2"], replay=["3"]),
        fit=dict(
            network=dict(hidden_dim=4),
            training=dict(
                learning_rate=0.01,
                weight_decay=0.01,
                epochs=2,
                seeds=[0, 1],
                patience=1,
                batch_size=2,
                delta_weight=1,
            ),
        ),
    )
    records = dict(train=[question(0), question(1)], validation=[question(2), question(3)])
    model, report = fit_hidden(tmp_path, records, meta, Encoder(), 4)
    assert len(report["bce_control"]["candidates"]) == 2
    records["validation"][1]["draws"][0]["success"] = [1] * 4
    other, _ = fit_hidden(tmp_path, records, meta, Encoder(), 4)
    assert model == other
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(dict(model=model, metadata=meta)))
    factory = build_factory("greedy_gain", checkpoint=path, model_sha256="sha")
    assert len(factory.model.batch_success(Encoder()([(1, 2)]), [32])[0]) == 4
    for cap in [15, 49]:
        with pytest.raises(ValueError):
            factory.model.batch_success(Encoder()([(1, 2)]), [cap])
    (tmp_path / model["weights"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        build_factory("greedy_gain", checkpoint=path, model_sha256="sha")
    path.write_text(json.dumps(dict(model={"owner": "greedy_gain"}, metadata=meta)))
    with pytest.raises(ValueError, match="owner"):
        build_factory("greedy_gain", checkpoint=path)


def test_answer_protocol_binding(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    pytest.importorskip("torch")
    cfg = dict(
        workflow=dict(reasoning_hard_cap=256, answer_budget=16),
        model=dict(dtype="bf16", backend="vllm"),
        evaluation={},
        task={},
        reasoning_budgets_per_query=[128],
    )
    meta = dict(forecast_protocol=protocol(cfg), hard_cap=256, interval=16, model_sha256="sha")
    cfg["workflow"]["reasoning_hard_cap"] = 192
    prepare_options(cfg, meta, tmp_path, "sha", {}, None)
    cfg["workflow"]["answer_budget"] = 8
    with pytest.raises(ValueError, match="protocol"):
        prepare_options(cfg, meta, tmp_path, "sha", {}, None)
