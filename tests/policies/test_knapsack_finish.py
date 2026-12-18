"""One batch, one CDF forecast and one immutable allocation."""

import json

import pytest

from vbl import VBLRuntime
from vbl_policies import Member, PolicyBatch, build_factory
from vbl_policies.knapsack_finish import KnapsackFinishPolicy, allocate
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


def test_grid_cap_tail_and_ties():
    members = (Member("a", "a", 31), Member("b", "b", 32))
    curves = [(0.4, 0.99), (0.4, 0.6)]

    def solve(b):
        return allocate(PolicyBatch(members, b, 1024), curves, 16)

    assert solve(0) == solve(15) == {"a": 0, "b": 0}
    assert solve(31) == {"a": 16, "b": 0}
    assert solve(32) == {"a": 16, "b": 16}
    assert solve(96) == {"a": 16, "b": 32}
    with pytest.raises(ValueError, match="coverage"):
        allocate(PolicyBatch(members, 1, 1024), [(0.1,), (0.2,)], 16)
    with pytest.raises(ValueError, match="nonmonotone"):
        allocate(PolicyBatch(members, 32, 1024), [(0.5, 0.1), curves[1]], 16)


@pytest.mark.parametrize("zero", [True, False])
def test_one_shot_early_eos_never_funds_other_requests(zero, monkeypatch, initial_backend):
    from vbl_policies.knapsack_finish import policy

    class Model:
        interval = 16
        cap = 64
        calls = 0

        def batch_cdf(self, states, caps):
            self.calls += 1
            assert len(states) == 4 and caps == [64] * 4
            if zero:
                return [(0.0,) * 4] * 4
            return [
                (0.05, 0.2, 0.5, 0.95),
                (0.05, 0.15, 0.45, 0.90),
                (0.05, 0.15, 0.3, 0.65),
                (0.02, 0.10, 0.20, 0.5),
            ]

    solves = []
    solver = policy.knapsack

    def counted(options, budget):
        solves.append(budget)
        return solver(options, budget)

    monkeypatch.setattr(policy, "knapsack", counted)
    model = Model()
    backend = initial_backend("ABCD")
    with VBLRuntime(backend) as rt:
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter(
                {s: "?" * n for s, n in zip("ABCD", [24, 50, 42, 75], strict=True)},
                dict.fromkeys("ABCD", "1"),
            ),
            NumericTask(),
            reasoning_policy_factory=KnapsackFinishPolicy(model),
            answer_budget=AnswerBudget.guaranteed(16),
        )
        result = wf.run(
            [TaskInput(s, {"question": s}) for s in "ABCD"],
            reasoning_budget=128,
            reasoning_hard_cap=64,
        )
        assert model.calls == 1 and solves == [128]
        rows = list(result.reasoning.rows.values())
        assert [row.granted for row in rows] == ([0] * 4 if zero else [64, 64, 0, 0])
        assert [row.grant_count for row in rows] == ([0] * 4 if zero else [1, 1, 0, 0])
        assert [row.output_tokens for row in rows] == ([0] * 4 if zero else [24, 50, 0, 0])
        assert sum(row.recycled for row in rows) == (0 if zero else 54)
        assert [r.allocation for r in rows] == [r.granted for r in rows]
        assert len(backend.reads) == 1 and result.reasoning.diagnostics["observation_rows"] == 4
        assert result.reasoning.diagnostics["prediction_calls"] == 1
        assert rows[-1].reason.value == "virtual_budget_exhausted"
        assert result.complete and result.answering.consumed == 4
        assert result.configuration["method_id"] == "knapsack_finish"


@pytest.mark.parametrize("owner", ["knapsack_finish", "max_finish", "greedy_finish"])
def test_legacy_and_foreign_checkpoints_rejected(tmp_path, owner):
    path = tmp_path / "predictor.json"
    path.write_text(
        json.dumps(
            dict(
                model=dict(owner=owner, schema=1 if owner != "greedy_finish" else 2),
                metadata=dict(method_id=owner),
            )
        )
    )
    with pytest.raises(ValueError, match="owner"):
        build_factory("knapsack_finish", checkpoint=path)


def test_private_fit_brier_reload_and_replay_isolation(tmp_path, fit_initial):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from vbl_policies.knapsack_finish.training.trainer import conditional_metrics

    class Encoder:
        model_sha256 = "base"

        def __call__(self, prompts):
            return torch.tensor(prompts, dtype=torch.bfloat16)

    rows = [
        dict(
            sample_id=str(i),
            prompt=[i, 1],
            draws=[
                dict(seed=2 * i, length=16, eos=True),
                dict(seed=2 * i + 1, length=256, eos=False),
            ],
        )
        for i in range(4)
    ]
    records = dict(train=rows[:2], validation=rows[2:])
    meta = dict(
        method_id="knapsack_finish",
        hard_cap=256,
        interval=16,
        representation="last_hidden_state",
        model_sha256="base",
        forecast_protocol="protocol",
        samples_per_question=2,
        partition=dict(selection=["2"], replay=["3"]),
        fit={"training": {"epochs": 3}},
    )
    model, report = fit_initial(records, meta, Encoder(), 2)
    assert model["owner"] == "knapsack_finish"
    assert len(report["candidates"]) == 3
    assert meta["validation"]["brier"] == min(m["brier"] for m in report["candidates"])
    assert {(v["age"], v["extra"]) for v in report["conditional"]} == {
        (a, e) for a in (64, 128, 192) for e in (16, 32, 64, 256 - a)
    }
    assert all(m["evaluated"] == 1 for m in report["conditional"])
    rows[-1]["draws"][1]["eos"] = True
    assert fit_initial(records, meta, Encoder(), 2)[0] == model
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(dict(metadata=meta, model=model)))
    factory = build_factory("knapsack_finish", checkpoint=path, model_sha256="base")
    curve = factory.model.batch_cdf(Encoder()([(2, 1)]), [192])[0]
    assert len(curve) == 16 and sorted(curve) == list(curve)
    expected = sum((p * p + (1 - p) ** 2) / 2 for p in curve) / 16
    assert expected == pytest.approx(meta["validation"]["brier"])
    with pytest.raises(ValueError, match="coverage"):
        factory.model.batch_cdf(Encoder()([(2, 1)]), [257])
    (tmp_path / model["weights"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        build_factory("knapsack_finish", checkpoint=path, model_sha256="base")
    assert conditional_metrics(torch.ones(1, 16), torch.ones(1, 16), 16, 2)[0]["brier"] is None
