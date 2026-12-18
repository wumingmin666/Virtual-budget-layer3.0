"""Public, method-neutral draws; private training data; no GPU needed."""

import json
import sys
from types import SimpleNamespace

import pytest

from vbl_experiments.config import resolve
from vbl_experiments.manifest import ROOT, digest, read, write
from vbl_experiments.resources import artifact, roots, trajectory_path
from vbl_experiments.storage import writer
from vbl_experiments.training import preparation, runner
from vbl_experiments.trajectories import collector
from vbl_experiments.trajectories.config import collection_config
from vbl_experiments.trajectories.identity import SEED_SCHEME, prompt_digest, seed_for
from vbl_experiments.trajectories.reader import TrajectoryReader
from vbl_experiments.trajectories.schema import observation, project
from vbl_experiments.trajectories.storage import publish
from vbl_policies.registry import LEARNED

DEFAULT = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct/main.json"

BASE = DEFAULT.parent
COLLECT = BASE / "collect.json"
TRAIN = BASE / "train/greedy_finish.json"


@pytest.mark.parametrize("name", LEARNED)
def test_source_reference_is_method_independent(name):
    from importlib import import_module

    cfg = resolve(BASE / "train" / f"{name}.json", split="training")
    method = import_module("vbl_policies." + name + ".training")
    params = read(ROOT / "configs/predictors" / (cfg["training"] + ".json"))
    preparation.check_params(method, cfg, params)
    assert callable(method.prepare) and callable(method.fit_prepared)
    assert (cfg["policy"], cfg["trajectory_version"]) == (name, "final-v1")


def test_one_public_source_and_separate_private_paths(tmp_path):
    paths = roots({"artifact_root": tmp_path})
    shared, private = set(), set()
    for method in LEARNED:
        cfg = resolve(BASE / "train" / f"{method}.json", paths, split="training")
        key = cfg["dataset_id"], cfg["model_id"]
        shared.add(trajectory_path(paths, *key, cfg["trajectory_version"]))
        for kind in ("derived", "features", "predictors"):
            version = cfg["version"] if kind == "predictors" else cfg["trajectory_version"]
            private.add(artifact(paths, kind, *key, cfg["policy"], version))
    assert len(shared) == 1 and len(private) == 3 * len(LEARNED)
    assert shared.isdisjoint(private)
    assert not list(tmp_path.iterdir())


def test_retired_formats_are_read_only_errors(tmp_path):
    old = tmp_path / "legacy"
    old.mkdir()
    config = old / "collect.json"
    with pytest.raises(FileNotFoundError, match="experiment-level"):
        collection_config(config, roots())
    write(config, {"collection_config": "../collect.json"})
    with pytest.raises(ValueError, match="experiment-level"):
        collection_config(config, roots())
    train = read(TRAIN)
    del train["trajectory_version"]
    train["base"] = str(BASE / "base.json")
    write(old / "train.json", train)
    with pytest.raises(ValueError, match="trajectory_version"):
        resolve(old / "train.json", split="training")
    write(old / "source.json", {"owner": "greedy_finish"})
    write(old / "train.jsonl", {"length": 12, "eos": True})
    original = {p.name: p.read_bytes() for p in old.iterdir()}
    with pytest.raises(ValueError, match="fresh version"):
        TrajectoryReader(old)
    assert {p.name: p.read_bytes() for p in old.iterdir()} == original


def test_protocol_and_config_boundaries(tmp_path):
    cfg = collection_config(COLLECT, roots())
    assert (
        cfg["workflow"]["reasoning_sampling"]
        == resolve(TRAIN, split="training")["workflow"]["reasoning_sampling"]
    )
    assert cfg["collection"]["seed"] == 1301 and "policy" not in cfg
    assert cfg["collection"]["splits"] == {"train": 6000, "validation": 700}
    with pytest.raises(ValueError):
        collection_config(COLLECT, roots(), smoke=[2, 1])
    with pytest.raises(ValueError):
        resolve(COLLECT, split="training")
    with pytest.raises(ValueError):
        resolve(TRAIN, split="collection")
    for i, extra in enumerate(
        [
            dict(splits={"test": 1}),
            dict(hard_cap=0),
            dict(unknown=True),
            dict(samples_per_question=True),
        ]
    ):
        raw = read(COLLECT)
        raw["base"] = str(BASE / "base.json")
        raw["collection"].update(extra)
        path = tmp_path / f"bad-{i}.json"
        write(path, raw)
        with pytest.raises(ValueError):
            collection_config(path, roots())
    with pytest.raises(ValueError, match="outside"):
        collector.collect(collection_config(COLLECT, roots(), smoke=[1, 2]), roots())


@pytest.fixture
def source(tmp_path):
    prompts = {
        s: {sid: dict(token_ids=[i + 1, 7], length=2) for i, sid in enumerate(ids)}
        for s, ids in [("train", "ab"), ("validation", "cde")]
    }
    protocol = dict(
        seed_scheme=SEED_SCHEME,
        seed=1301,
        dataset_id="gsm8k",
        dataset_version="v1",
        model_sha256="mock",
        hard_cap=4,
        smoke=True,
        eos_ids=[99],
        sampling={},
        splits={"train": 2, "validation": 3},
        prompt_sha256=prompt_digest(prompts),
    )
    plan = dict(
        version="v1",
        protocol=protocol,
        acquisition=dict(batch_size=1, engine="vbl"),
        parent=None,
        samples_per_question=2,
        start=0,
        save_text=False,
    )
    calls = []

    def run(jobs):
        for sid, i, _ids, seed in reversed(list(jobs)):
            calls.append((sid, i, seed))
            yield sid, i, [1, 2, 3, 99 if i == 0 else 4], i == 0

    def generate(split, batch, start, end):
        return collector.sample_batch(run, protocol, split, batch, start, end)

    return SimpleNamespace(
        plan=plan, path=tmp_path / "v1", prompts=prompts, generate=generate, calls=calls
    )


def test_restart_atomicity_and_ownership(source):
    s = source

    def stop(split, batch, start, end):
        if "b" in batch:
            raise InterruptedError
        return s.generate(split, batch, start, end)

    with writer(s.path), pytest.raises(BlockingIOError), writer(s.path):
        pass
    with pytest.raises(InterruptedError):
        publish(s.path, s.plan, s.prompts, stop)
    assert not s.path.exists() and len(s.calls) == 2
    with pytest.raises(ValueError, match="incompatible"):
        publish(s.path, dict(s.plan, samples_per_question=3), s.prompts, s.generate)
    publish(s.path, s.plan, s.prompts, s.generate)
    reader = TrajectoryReader(s.path)
    reader.verify(s.prompts)
    assert not (s.path.parent / ".v1.pending").exists()
    assert {p.name for p in s.path.iterdir()} == {*reader.meta["files"], "manifest.json"}
    assert len(s.calls) == len({x[-1] for x in s.calls}) == 10
    with pytest.raises(FileExistsError):
        publish(s.path, s.plan, s.prompts, s.generate)
    row = next(reader.rows("train", 2, 4))
    assert set(row) == {"prompt", "sample_id", "draws", "split"}
    assert [d["draw_id"] for d in row["draws"]] == [0, 1]
    assert [d["eos"] for d in row["draws"]] == [True, False]
    assert row["draws"][0]["seed"] == seed_for(reader.protocol, "train", "a", 0)
    assert len(list(reader.rows("train", 1, 2))[0]["draws"]) == 1
    for n, cap in [(3, 4), (2, 5), (0, 1)]:
        with pytest.raises(ValueError, match="available"):
            reader.require(n, cap)
    with pytest.raises(ValueError):
        list(reader.rows("test", 1, 2))


def test_tampered_completed_shard(source):
    s = source

    def stop(split, batch, start, end):
        if s.calls:
            raise InterruptedError
        return s.generate(split, batch, start, end)

    with pytest.raises(InterruptedError):
        publish(s.path, s.plan, s.prompts, stop)
    shard = next((s.path.parent / ".v1.pending/shards").glob("*.jsonl"))
    shard.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        publish(s.path, s.plan, s.prompts, s.generate)


def test_extend_and_tampering(source):
    s = source
    publish(s.path, s.plan, s.prompts, s.generate)
    root = TrajectoryReader(s.path)
    child = s.path.parent / "v2"
    plan = dict(
        s.plan,
        version="v2",
        samples_per_question=3,
        start=2,
        parent=dict(version="v1", sha256=root.sha),
    )
    publish(child, plan, s.prompts, s.generate)
    assert len(s.calls) == 15 and all(i == 2 for _, i, _ in s.calls[-5:])
    assert digest(s.path / "manifest.json") == root.sha
    reader = TrajectoryReader(child)
    reader.verify(s.prompts)
    assert list(reader.rows("train", 2, 4)) == list(root.rows("train", 2, 4))
    assert reader.meta["statistics"]["new_draws"] == 5
    assert "prompt" not in json.loads((child / "train.delta.jsonl").read_text().splitlines()[0])
    (s.path / "train.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        TrajectoryReader(child)


@pytest.mark.parametrize(
    "case,error,reason",
    [
        ("missing", FileNotFoundError, "missing published"),
        ("cycle", ValueError, "cycle"),
        ("digest", ValueError, "changed source"),
        ("gap", ValueError, "gap"),
        ("engine", ValueError, "incompatible parent"),
    ],
)
def test_invalid_parent(source, case, error, reason):
    s = source
    publish(s.path, s.plan, s.prompts, s.generate)
    parent = dict(version="v1", sha256=TrajectoryReader(s.path).sha)
    if case in ("missing", "cycle"):
        parent["version"] = "unknown" if case == "missing" else "v2"
    if case == "digest":
        parent["sha256"] = "0" * 64
    child = s.path.parent / "v2"
    plan = dict(
        s.plan, version="v2", samples_per_question=4, start=3 if case == "gap" else 2, parent=parent
    )
    if case == "engine":
        plan["acquisition"] = dict(batch_size=1, engine="native")
    publish(child, plan, s.prompts, s.generate)
    with pytest.raises(error, match=reason):
        TrajectoryReader(child)


@pytest.mark.parametrize("case", ["seed", "duplicate", "gap", "label"])
def test_invalid_draw_not_published(source, case):
    s = source

    def broken(*args):
        rows = s.generate(*args)
        draws = rows[0]["draws"]
        if case == "seed":
            draws[0]["seed"] += 1
        elif case == "duplicate":
            draws[1] = draws[0]
        elif case == "gap":
            draws.pop()
        else:
            draws[0]["correct"] = True
        return rows

    with pytest.raises(ValueError):
        publish(s.path, s.plan, s.prompts, broken)
    assert not s.path.exists()


def test_seeds_independent_of_batching_and_question_order(source):
    s = source
    publish(s.path, s.plan, s.prompts, s.generate)
    calls = sorted(s.calls)
    s.calls.clear()
    for split, rows in s.prompts.items():
        s.generate(split, dict(reversed(list(rows.items()))), 0, 2)
    assert sorted(s.calls) == calls


@pytest.mark.parametrize(
    "tokens,expected",
    [
        ([1, 99], (2, True)),
        ([1, 2, 99], (3, True)),
        ([1, 2, 3, 99], (3, False)),
        ([1, 2, 3, 4], (3, False)),
    ],
)
def test_truncation_cannot_leak_text_or_future_eos(tokens, expected):
    draw = observation(tokens, 7, 0, [99], 4, str)
    d = project(dict(draws=[draw]), 1, 3, str)["draws"][0]
    assert (d["length"], d["eos"]) == expected
    assert d["text"] == str(tokens[:3]) and d["token_ids"] == tokens[:3]
    assert draw["token_ids"] == tokens
    if len(tokens) > 3:
        assert "text" not in project(dict(draws=[draw]), 1, 3)["draws"][0]


@pytest.mark.parametrize("ids", [[1, 2], [99, 1, 2, 3], [], [True, 99], [1, 2, 3, 4, 99]])
def test_malformed_records(ids):
    with pytest.raises(ValueError):
        observation(ids, 1, 0, [99], 4)


def test_private_preparation_and_reuse(source, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from vbl_policies.common.hidden import PromptEncoder

    s = source
    cfg = resolve(TRAIN, split="training")
    paths = roots({"artifact_root": tmp_path})
    target = trajectory_path(paths, cfg["dataset_id"], cfg["model_id"], "v1")
    publish(target, s.plan, s.prompts, s.generate)
    index = {k: dict(ids=sorted(rows), dataset_sha256=k) for k, rows in s.prompts.items()}

    def describe(*args):
        return (
            s.plan["protocol"],
            s.prompts,
            index,
            SimpleNamespace(decode=str, config=SimpleNamespace(text_config={"d_model": 4})),
        )

    monkeypatch.setattr(preparation, "describe", describe)
    calls = []

    def encode(self, prompts):
        calls.append(len(prompts))
        return torch.ones(len(prompts), 4, dtype=torch.bfloat16)

    monkeypatch.setattr(PromptEncoder, "__call__", encode)
    params: dict = dict(
        data=dict(draws_per_question=2, hard_cap=4),
        interval=2,
        training=dict(epochs=1, seeds=[0]),
        feature="post_norm_last_valid_bf16_v1",
    )
    from vbl_policies.greedy_finish import training

    def train(*, name="x", prepare=False, check=False):
        args = SimpleNamespace(
            source_version="v1",
            auto_collect=None,
            smoke=None,
            version=name,
            prepare_only=prepare,
            check=check,
        )
        preparation.train_shared(args, cfg, params, training, paths)

    train(check=True)
    assert not (tmp_path / "features").exists()
    train(prepare=True)
    assert calls == [3] and not (tmp_path / "predictors").exists()
    labels = next((tmp_path / "derived").rglob("labels.safetensors"))
    assert load_file(labels)["labels"].tolist() == [[0, 0.5, 0.5]] * 3
    train()
    params["training"]["learning_rate"] = 0.001
    train(name="y")
    assert len(list((tmp_path / "predictors").rglob("publication.json"))) == 2
    params["interval"] = 1
    train(prepare=True)
    assert calls == [3] and len(list((tmp_path / "derived").rglob("labels.safetensors"))) == 2
    assert len(s.calls) == 10
    params["interval"] = 2
    from tools.policies import shared_replay
    from tools.policies.greedy_finish.replay import shared_rows

    monkeypatch.setattr(shared_replay, "describe", describe)
    folder = artifact(paths, "predictors", cfg["dataset_id"], cfg["model_id"], "greedy_finish", "x")
    meta = read(folder / "predictor.json")["metadata"]
    assert meta["feature_spec"] == dict(name=params["feature"], width=4, dtype="bfloat16")

    def different_decoder(*args):
        protocol, prompts, index, adapter = describe(*args)
        adapter.config = SimpleNamespace(n_embd=8)
        return protocol, prompts, index, adapter

    with monkeypatch.context() as patch:
        patch.setattr(shared_replay, "describe", different_decoder)
        with pytest.raises(ValueError, match="feature"):
            shared_rows(folder, meta)
    with pytest.raises(ValueError, match="wrong trajectory version"):
        shared_rows(folder, meta, target.with_name("wrong"))
    data, held, states = shared_rows(folder, meta)
    assert set(data) == {"validation"}
    assert {r["sample_id"] for r in held} == set(meta["partition"]["replay"])
    assert len(states) == 2 and calls == [3, 2]
    full, _, _ = shared_rows(folder, meta, include_train=True)
    assert len(full["train"]) == 2
    assert calls == [3, 2]
    manifest = target / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed source manifest"):
        shared_rows(folder, meta)
    manifest.write_bytes(manifest.read_bytes()[:-1])
    labels.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed derived"):
        train(prepare=True)


def test_missing_source_and_auto_collect_preflight(tmp_path, monkeypatch):
    argv = ["train", "--config", str(TRAIN), "--artifact-root", str(tmp_path), "--check"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError, match="collect.json"):
        runner.train()
    calls = []
    monkeypatch.setattr(
        collector, "collect", lambda cfg, paths, check: calls.append((cfg["smoke"], check))
    )
    argv.extend(["--auto-collect", str(COLLECT), "--smoke", "2", "2"])
    runner.train()
    assert calls == [(True, True)] and not list(tmp_path.iterdir())
    argv.remove(str(COLLECT))
    runner.train()
    assert calls == [(True, True)] * 2 and not list(tmp_path.iterdir())
    argv.extend(["--source-version", "other"])
    with pytest.raises(ValueError, match="does not match"):
        runner.train()


def test_external_training_config_still_checks_model_and_method(tmp_path, monkeypatch):
    settings = read(TRAIN)["training"]
    config = tmp_path / "settings" / (settings + ".json")
    config.parent.mkdir(parents=True)
    params = read(ROOT / "configs/predictors" / (settings + ".json"))
    params["data"]["draws_per_question"] = 4
    write(config, params)
    recorded = []
    monkeypatch.setattr(
        runner, "train_shared", lambda args, cfg, values, *rest: recorded.append(values)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config",
            str(TRAIN),
            "--predictor-config-root",
            str(tmp_path / "settings"),
            "--check",
        ],
    )
    runner.train()
    assert recorded == [params]
    for field in ["method_id", "model"]:
        config.write_text(json.dumps({**params, field: "other"}))
        with pytest.raises(SystemExit):
            runner.train()
    assert recorded == [params]
