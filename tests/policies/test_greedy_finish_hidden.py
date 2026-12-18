from types import SimpleNamespace

import pytest

from vbl_experiments.manifest import write
from vbl_experiments.protocol import partition
from vbl_policies import FixedPolicy, Member, PolicyBatch, build_factory
from vbl_policies.greedy_finish.protocol import protocol

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")


def test_last_valid_token_not_padding_or_first_output():
    from vbl_policies.common.hidden import last_hidden

    class Backbone:
        device = "cpu"
        config = SimpleNamespace(hidden_size=1)

        def __call__(self, input_ids, attention_mask, use_cache):
            assert not use_cache and not torch.is_grad_enabled()
            assert input_ids.tolist() == [[3, 0, 0], [4, 5, 6]]
            assert attention_mask.tolist() == [[1, 1, 0], [1, 1, 1]]
            return SimpleNamespace(last_hidden_state=input_ids.cumsum(1).unsqueeze(-1))

    result = last_hidden(Backbone(), [[3, 0], [4, 5, 6]])
    assert result.tolist() == [[3], [15]] and result.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="prompt"):
        last_hidden(Backbone(), [[]])


def test_soft_targets_eos_at_cap_and_truncation():
    from vbl_policies.greedy_finish.training.labels import targets

    samples = [
        dict(seed=i, length=n, eos=eos)
        for i, (n, eos) in enumerate([(1, True), (4, True), (8, True), (8, False)])
    ]
    assert targets([dict(draws=samples)], 8, 4, 4).tolist() == [[0.5, 0.25, 0.25]]
    with pytest.raises(ValueError, match="duplicate"):
        targets([dict(draws=samples * 2)], 8, 4, 8)
    samples[-1]["length"] = 7
    with pytest.raises(ValueError, match="incomplete"):
        targets([dict(draws=samples)], 8, 4, 4)


def test_collection_uses_unique_seeds_and_no_answer_labels():
    from vbl_experiments.trajectories.collector import sample_batch
    from vbl_experiments.trajectories.identity import seed_for

    seen = []
    protocol = dict(dataset_id="d", dataset_version="v", seed=40, hard_cap=8, eos_ids=[99])
    batch = {sid: dict(token_ids=[1]) for sid in "ab"}

    def run(jobs):
        for sid, i, _, seed in reversed(list(jobs)):
            seen.append(seed)
            eos = sid == "b"
            yield sid, i, [1] * 7 + [99 if eos else 1], eos

    for split in ("train", "validation"):
        rows = sample_batch(run, protocol, split, batch, 0, 3)
        for r in rows:
            assert set(r) == {"prompt", "split", "sample_id", "draws"}
            assert [d["seed"] for d in r["draws"]] == [
                seed_for(protocol, split, r["sample_id"], i) for i in range(3)
            ]
            for d in r["draws"]:
                assert set(d) == {"length", "eos", "draw_id", "seed", "token_ids", "finish_reason"}
        assert [r["draws"][0]["eos"] for r in rows] == [False, True]
    assert len(set(seen)) == 12


def test_protocol_separates_budget_from_generation():
    cfg = dict(
        task={"template": "one"},
        model=dict(dtype="bfloat16", backend="vllm"),
        workflow=dict(reasoning_sampling={"temperature": 0.7}, reasoning_hard_cap=256),
    )
    p = protocol(cfg)
    cfg["workflow"]["reasoning_hard_cap"] = 128
    cfg["reasoning_budgets_per_query"] = [64]
    assert protocol(cfg) == p
    cfg["task"]["template"] = "two"
    assert protocol(cfg) != p
    cfg["task"]["template"] = "one"
    cfg["workflow"]["reasoning_sampling"]["temperature"] = 0.8
    assert protocol(cfg) != p
    split = partition({"validation": {"ids": list(range(700))}})
    assert len(split["selection"]) == 400 and len(split["replay"]) == 300


class TinyEncoder:
    model_sha256 = "model-A"

    def __init__(self):
        self.calls = 0

    def __call__(self, prompts):
        self.calls += 1
        return torch.tensor([[p[0], p[-1]] for p in prompts], dtype=torch.bfloat16)


def test_fit_freeze_replay_cross_cap_and_integrity(tmp_path, fit_initial, monkeypatch):
    from tools.policies.greedy_finish.replay import replay
    from vbl_policies.greedy_finish.predictor import GreedyFinishPredictor

    torch.set_num_threads(1)
    rows = [
        dict(
            sample_id=k,
            prompt=[i, 2],
            draws=[dict(seed=i * 2, length=3, eos=True), dict(seed=i * 2 + 1, length=8, eos=False)],
        )
        for i, k in enumerate("abcd")
    ]
    data = dict(train=rows[:2], validation=rows[2:])
    meta = dict(
        method_id="greedy_finish",
        hard_cap=8,
        interval=4,
        samples_per_question=2,
        forecast_protocol="task",
        model_sha256="model-A",
        train_count=2,
        representation="last_hidden_state",
        partition=dict(selection=["c"], replay=["d"]),
    )
    enc = TinyEncoder()
    model, report = fit_initial(data, meta, enc, 2)
    assert enc.calls == 2
    assert len(report["candidates"]) == 6 and model["head"] == "mlp"
    assert meta["validation"]["nll"] == min(
        r["metrics"]["nll"] for r in report["candidates"] if r["metrics"]["head"] == "mlp"
    )
    # Held-out labels must not influence the frozen weights or the selected seed.
    from copy import deepcopy

    held = deepcopy(rows[-1])
    rows[-1]["draws"][0]["length"] = 8
    same, _ = fit_initial(data, meta, enc, 2)
    assert same == model and enc.calls == 2
    write(tmp_path / "selection.json", report)
    checkpoint = tmp_path / "predictor.json"
    write(checkpoint, {"metadata": meta, "model": model})
    predictor = GreedyFinishPredictor(checkpoint, enc.model_sha256)
    states = enc([(7, 8)])
    full = predictor.batch_cdf(states, [8])[0]
    assert 0 < full[0] < full[1] < 1 and predictor.batch_cdf(states, [4])[0] == full
    with pytest.raises(ValueError, match="coverage"):
        predictor.batch_cdf(states, [9])
    factory = build_factory(
        "greedy_finish", checkpoint=checkpoint, model_sha256=enc.model_sha256, quantum=2
    )
    batch = PolicyBatch((Member("a", "a", 4, (1, 2)), Member("b", "b", 8, (3, 4))), 8, 64)
    calls = enc.calls
    prepared = factory.prepare(batch)
    assert prepared.prediction_calls == 0 and enc.calls == calls
    assert hasattr(prepared.policy, "observations")
    with pytest.raises(ValueError, match="BF16"):
        predictor.batch_cdf(states.float(), [8])
    monkeypatch.setattr(
        "tools.policies.greedy_finish.replay.shared_rows",
        lambda *_: ({}, [held], enc([held["prompt"]])),
    )
    result = replay(tmp_path, [4], [2], 2, 2)
    assert result["questions"] == 1 and len(result["results"]) == 5
    assert all(r["natural_eos"] == 1 for r in result["results"])
    enc.model_sha256 = "model-B"
    with pytest.raises(ValueError, match="matching"):
        GreedyFinishPredictor(checkpoint, enc.model_sha256)
    enc.model_sha256 = "model-A"
    (tmp_path / model["weights"]).write_bytes(b"bad")
    with pytest.raises(ValueError, match="weights changed"):
        GreedyFinishPredictor(checkpoint, enc.model_sha256)


def test_replay_distinguishes_eos_at_cap_from_censoring():
    from tools.policies.greedy_finish.replay import rollout

    rows = [dict(sample_id=i, draws=[dict(length=8, eos=i == "a")]) for i in "ab"]
    assert rollout(rows, 0, 8, 8, FixedPolicy()) == (1, 16)


def test_diagnostics_follow_actual_question_and_batch_counts(tmp_path):
    import json

    import numpy as np

    from tools.analysis.paired import paired_delta
    from tools.policies.greedy_finish.diagnostics import cell_outcomes

    predictions = []
    scores = []
    for i in range(5):
        key = {"sample_id": str(i)}
        predictions.append(
            json.dumps(
                dict(
                    key=key,
                    batch_id=i // 2,
                    reasoning=dict(reason="natural_eos", token_ids=[1, 2]),
                    finalization=None,
                    reasoning_answer={"status": "valid"},
                )
            )
        )
        scores.append(json.dumps(dict(key=key, scorable=True, correct=True)))
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "predictions.jsonl").write_text("\n".join(predictions))
    (tmp_path / "evaluation/scores.jsonl").write_text("\n".join(scores))
    keys, observations = cell_outcomes(tmp_path, 5, 2)
    assert keys == list("01234") and observations.shape == (5, 5)
    assert paired_delta(np.stack([observations]), 2)["correct"]["delta_pp"] == 100
    for n, size in ((4, 2), (5, 3)):
        with pytest.raises(ValueError, match="batching"):
            cell_outcomes(tmp_path, n, size)


def test_diagnostics_use_manifest_budget_and_seed(tmp_path, monkeypatch):
    import numpy as np

    from tools.policies.greedy_finish import diagnostics

    run = tmp_path / "run"
    (run / "report").mkdir(parents=True)
    cfg = dict(
        dataset={"split": "test", "samples": 2},
        batch_size=2,
        reasoning_budgets_per_query=[80],
        seeds=[7],
    )
    write(run / "manifest.json", dict(setting=cfg, layout="runs", setting_sha256="s"))
    methods = (*diagnostics.CONTROLS, diagnostics.TREATMENT)
    counts = dict(natural_eos=0, correct=0, reasoning_tokens=0, forced=0)
    report = dict(
        status="complete",
        setting_sha256="s",
        runs=[{} for _ in methods],
        limit=None,
        methods={name: {"checkpoint": "id"} for name in methods},
        groups={"80": {name: counts for name in methods}},
    )
    write(run / "report/summary.json", report)

    def outcomes(folder, questions, batch_size):
        assert folder.parts[-2:] == ("budget-80", "seed-7")
        assert questions == batch_size == 2
        return ["a", "b"], np.zeros((questions, 5))

    monkeypatch.setattr(diagnostics, "cell_outcomes", outcomes)
    assert list(diagnostics.paired_results(tmp_path, "id")) == ["80"]
