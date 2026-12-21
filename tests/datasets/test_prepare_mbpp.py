"""Unit tests for deterministic MBPP sanitized preparation and manifest verification."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location("prepare_mbpp", ROOT / "scripts/prepare_mbpp.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _raw_row(task_id: int) -> dict[str, object]:
    return {
        "task_id": task_id,
        "prompt": f"Return x plus {task_id}.",
        "code": f"def add_{task_id}(x):\n    return x + {task_id}",
        "test_imports": ["import math"] if task_id % 2 == 0 else [],
        "test_list": [
            f"assert add_{task_id}(0) == {task_id}",
            f"assert add_{task_id}(1) == {task_id + 1}",
        ],
    }


def _raw_splits() -> dict[str, list[dict[str, object]]]:
    return {
        "train": [_raw_row(i) for i in range(100, 108)],
        "validation": [_raw_row(i) for i in range(200, 204)],
        "prompt": [_raw_row(i) for i in range(1, 8)],
        "test": [_raw_row(i) for i in range(300, 305)],
    }


def test_build_records_deterministic_and_verified() -> None:
    mod = _load_prepare_module()
    raw = _raw_splits()
    files1, stats1 = mod.build_records(raw, development_count=4, verify_solutions=True)
    files2, stats2 = mod.build_records(raw, development_count=4, verify_solutions=False)
    assert files1 == files2
    assert stats1["train"] == 8
    assert stats1["validation"] == 4
    assert stats1["development"] == 4
    assert stats1["calibration"] == 3
    assert stats1["test"] == 5
    assert stats1["reference_verified_passed"] == 24
    assert stats1["reference_verified_failed_ids"] == []

    first_test = json.loads(files1["test"].decode("utf-8").splitlines()[0])
    assert "assert add_300(0) == 300" in first_test["question"]
    assert "assert add_300(1) == 301" in first_test["question"]


def test_build_records_rejects_overlap_and_manifest_roundtrip(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    raw = _raw_splits()
    raw["train"].append(raw["test"][0])
    with pytest.raises(ValueError, match="duplicate"):
        mod.build_records(raw, verify_solutions=False)

    clean = _raw_splits()
    manifest_path = tmp_path / "v1.manifest.json"
    out1 = tmp_path / "out1"
    manifest, _ = mod.write_manifest(clean, out1, manifest_path, None, verify_solutions=False)

    out2 = tmp_path / "out2"
    mod.prepare(clean, out2, manifest, verify_solutions=False)
    for name in ("train", "validation", "calibration", "test"):
        assert (out1 / f"{name}.jsonl").read_bytes() == (out2 / f"{name}.jsonl").read_bytes()
