import sys

import pytest

from tools.analysis.summarize import summarize
from vbl_experiments import runner
from vbl_experiments.config import resolve
from vbl_experiments.dataset import batches_for
from vbl_experiments.manifest import DEFAULT, digest, read, write
from vbl_experiments.partitions import check_unique
from vbl_experiments.protocol import EDITION, publication, training_identity, validate_predictor
from vbl_experiments.resources import roots
from vbl_policies.registry import METHODS

MAIN = DEFAULT.parent.parent / "main.json"


def test_matrix(monkeypatch, capsys):
    cfg = resolve(MAIN)
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    for entry in cfg["methods"][2:]:
        assert (
            read(MAIN.parent / entry["policy"] / "train.json")["version"]
            == entry["predictor_version"]
        )
    monkeypatch.setattr(sys, "argv", ["run", "--config", str(MAIN), "--formal", "--preview"])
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
    cfg = resolve(MAIN)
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


def test_dev_cli(tmp_path, monkeypatch):
    out = tmp_path / "dev"
    config = DEFAULT.parent / "fake.json"
    data = tmp_path / "data"
    spec = resolve(config, roots(project=tmp_path), "development")["dataset"]
    from pathlib import Path

    file = Path(spec["path"])
    file.parent.mkdir(parents=True)
    file.write_text('{"question":"one","answer":"#### 1"}\n')
    original = runner.resolve

    def resolve_dev(path, paths, split):
        assert split == "development"
        cfg = original(path, paths, split)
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
    runner.main()
    result = summarize(out)
    assert result["split"] == "development" and len(result["runs"]) == 4
    cell = out / "runs/fixed/budget-128/seed-0/completed.json"
    cell.rename(tmp_path / "pending")
    assert not summarize(out)["groups"]


def test_cross_run_conditions():
    from vbl_experiments.manifest import comparison_identity

    cfg = resolve(MAIN)
    common = comparison_identity(dict(setting=cfg))
    cfg["methods"] = [{"policy": "round_robin", "options": {"capacity": 8, "quantum": 8}}]
    assert comparison_identity(dict(setting=cfg)) == common
    cfg["batch_size"] = 16
    assert comparison_identity(dict(setting=cfg)) != common


def test_reject_old_manifest(tmp_path):
    write(tmp_path / "manifest.json", dict(setting=resolve(MAIN)))
    with pytest.raises(ValueError, match="edition"):
        summarize(tmp_path)
