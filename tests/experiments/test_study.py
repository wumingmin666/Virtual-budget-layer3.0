import sys

import pytest

from tools.analysis.summarize import summarize
from vbl_experiments import runner
from vbl_experiments.config import resolve
from vbl_experiments.dataset import batches_for
from vbl_experiments.manifest import ROOT, digest, read, write
from vbl_experiments.partitions import check_unique
from vbl_experiments.protocol import EDITION, publication, training_identity, validate_predictor
from vbl_experiments.resources import roots
from vbl_policies.registry import METHODS

MAIN = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct/main.json"


def test_matrix(monkeypatch, capsys):
    cfg = resolve(MAIN, budgets=[128, 192])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    for entry in cfg["methods"][2:]:
        assert (
            read(MAIN.parent / "train" / f"{entry['policy']}.json")["version"]
            == entry["predictor_version"]
        )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--config", str(MAIN), "--budgets", "128", "192", "--formal", "--preview"],
    )
    runner.main()
    assert "48 cells 63312 records" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["run", "--formal", "--limit", "1"])
    with pytest.raises(SystemExit):
        runner.main()
    cfg["methods"][0]["options"] = {"allocations": {}}
    with pytest.raises(ValueError, match="equal allocation"):
        runner.factories_for(cfg, roots(), "model")


def test_slices(tmp_path):
    path = tmp_path / "data"
    path.write_text(
        '{"id":"a","question":"one","answer":"#### 1"}\n'
        '{"id":"b","question":"two","answer":"#### 2"}\n'
    )
    spec = dict(
        path=str(path),
        sha256=digest(path),
        source_samples=2,
        samples=1,
        dataset_id="x",
        format="gsm8k",
        split="development",
    )
    dev = batches_for(spec, 32)
    cal = batches_for(dict(spec, split="calibration", offset=1), 32)
    check_unique(dict(dev=dev, cal=cal))
    with pytest.raises(ValueError, match="duplicate"):
        check_unique(dict(dev=dev, cal=dev))
    with pytest.raises(ValueError):
        batches_for(spec, 32, 2)


def test_publication(tmp_path):
    cfg = resolve(MAIN, budgets=[128, 192])
    index = dict(
        train=dict(ids=["t"], dataset_sha256="t"),
        validation=dict(ids=["a", "b"], dataset_sha256="v"),
    )
    partition = dict(selection=["a"], replay=["b"])
    cfg["training_identity"] = training_identity(index, partition)
    with pytest.raises(ValueError):
        training_identity(index, dict(selection=["b"], replay=["a"]))
    meta = dict(
        edition=EDITION,
        model_id=cfg["model_id"],
        dataset_id="gsm8k",
        dataset_version="v1",
        predictor_version="fresh",
        source_schema="raw_trajectory_v1",
        source_version="raw-test",
        source_sha256="a" * 64,
        partition=partition,
        smoke=False,
        **cfg["training_identity"],
    )
    for name in ("predictor.json", "training_config.json", "selection.json", "head.safetensors"):
        write(tmp_path / name, {})
    write(tmp_path / "publication.json", publication(tmp_path))

    def verify(**changes):
        validate_predictor(cfg, {**meta, **changes}, tmp_path / "predictor.json", "fresh")

    verify()
    for change in (
        dict(edition=None),
        dict(source_schema=None),
        dict(source_sha256=""),
        dict(smoke=True),
        dict(model_id="wrong"),
        dict(partition={}),
        dict(train_count=99),
        dict(dataset_sha256="wrong"),
    ):
        with pytest.raises(ValueError):
            verify(**change)
    (tmp_path / "head.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verify()


@pytest.mark.parametrize("subset", [False, True])
def test_dev_cli(tmp_path, monkeypatch, subset):
    out = tmp_path / "dev"
    config = MAIN.parent / "fake.json"
    data = tmp_path / "data"
    spec = resolve(config, roots(project=tmp_path), "development")["dataset"]
    from pathlib import Path

    file = Path(spec["path"])
    file.parent.mkdir(parents=True)
    file.write_text('{"question":"one","answer":"#### 1"}\n')
    original = runner.resolve

    def resolve_dev(path, paths, split, **kwargs):
        assert split == "development"
        cfg = original(path, paths, split, **kwargs)
        cfg["dataset"].update(sha256=digest(file), samples=1, source_samples=1)
        cfg["methods"][1]["options"] = {"capacity": 8, "quantum": 8}
        return cfg

    monkeypatch.setattr(runner, "resolve", resolve_dev)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--config",
            str(config),
            "--output",
            str(out),
            "--data-root",
            str(data),
            "--limit",
            "1",
        ],
    )
    if subset:
        sys.argv.extend(["--methods", "fixed"])
    runner.main()
    result = summarize(out)
    assert result["split"] == "development" and len(result["runs"]) == (2 if subset else 4)
    if subset:
        assert read(out / "manifest.json")["setting"]["methods"] == [{"policy": "fixed"}]
        assert not (out / "runs/round_robin").exists()
    cell = out / "runs/fixed/budget-128/seed-0/completed.json"
    cell.rename(tmp_path / "pending")
    assert not summarize(out)["groups"]


def test_cross_run_conditions():
    from vbl_experiments.manifest import comparison_identity

    cfg = resolve(MAIN, budgets=[128, 192])
    common = comparison_identity(dict(setting=cfg))
    cfg["methods"] = [{"policy": "round_robin", "options": {"capacity": 8, "quantum": 8}}]
    assert comparison_identity(dict(setting=cfg)) == common
    cfg["batch_size"] = 16
    assert comparison_identity(dict(setting=cfg)) != common


def test_reject_old_manifest(tmp_path):
    write(tmp_path / "manifest.json", dict(setting=resolve(MAIN, budgets=[128, 192])))
    with pytest.raises(ValueError, match="edition"):
        summarize(tmp_path)


@pytest.mark.parametrize(
    "model,tagged", [("qwen2.5-1.5b-instruct", False), ("deepseek-r1-distill-qwen-1.5b", True)]
)
def test_model_specific_visibility_in_all_experiment_paths(tmp_path, model, tagged):
    import json

    from vbl_workflows import OutputProtocol

    settings = []
    for split, path in [
        ("development", MAIN),
        ("collection", MAIN.parent / "collect.json"),
        ("training", MAIN.parent / "train/live_correct.json"),
    ]:
        original = read(path)
        config = {
            **original,
            "base": str((path.parent / original["base"]).resolve()),
            "model": model,
        }
        if split == "training":
            config["training"] = "live_correct/" + model
        target = tmp_path / (split + ".json")
        target.write_text(json.dumps(config))
        cfg = resolve(target, split=split, budgets=[128])
        assert cfg["model_id"] == model
        rule = OutputProtocol.from_config(cfg["model"])
        assert rule == (OutputProtocol() if tagged else None)
        settings.append(cfg["model"])
    assert settings[0] == settings[1] == settings[2]


@pytest.mark.parametrize("names", [[], ["fixed", "fixed"], ["missing"]])
def test_reject_invalid_method_selection(names, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--config", str(MAIN), "--preview", "--budgets", "80", "--methods", *names],
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


def test_subset_only_checks_selected_dependencies(monkeypatch):
    config = MAIN.parent.parent / "deepseek-r1-distill-qwen-1.5b/main.json"
    captured = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--config",
            str(config),
            "--preview",
            "--budgets",
            "80",
            "--methods",
            "live_gain",
            "fixed",
        ],
    )
    monkeypatch.setattr(runner, "preview", lambda cfg, *args: captured.extend(cfg["methods"]))
    runner.main()
    assert captured == [
        entry for entry in read(config)["methods"] if entry["policy"] in {"fixed", "live_gain"}
    ]
