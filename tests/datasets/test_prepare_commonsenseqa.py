"""Unit tests for deterministic CommonsenseQA preparation and manifest verification."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_commonsenseqa", ROOT / "scripts/prepare_commonsenseqa.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(idx: int, key: str | None = None) -> dict[str, object]:
    labels = ["A", "B", "C", "D", "E"]
    return {
        "id": f"id-{idx:05d}",
        "question": f"Sample commonsense question number {idx}?",
        "question_concept": f"concept-{idx}",
        "choices": {"label": labels, "text": [f"opt-{lbl}-{idx}" for lbl in labels]},
        "answerKey": key or labels[idx % 5],
    }


def test_build_records_dedup_stratified_and_deterministic() -> None:
    mod = _load_prepare_module()
    raw_val = [_row(1000 + i) for i in range(6)]
    # Include one exact overlap with test and one internal duplicate in train.
    raw_train = [_row(i) for i in range(40)] + [raw_val[0], _row(0)]

    files1, stats1 = mod.build_records(
        raw_train, raw_val, train_count=20, validation_count=10, development_count=4
    )
    files2, stats2 = mod.build_records(
        raw_train, raw_val, train_count=20, validation_count=10, development_count=4
    )
    assert files1 == files2
    assert stats1 == stats2
    assert stats1["dropped_test_overlap"] == 1
    assert stats1["dropped_internal_duplicate"] == 1
    assert stats1["train"] == 20
    assert stats1["validation"] == 10
    assert stats1["development"] == 4
    assert stats1["calibration"] == 6
    assert stats1["test"] == 6

    train_rows = [json.loads(line) for line in files1["train"].decode("utf-8").splitlines()]
    # Stratified across A..E -> 4 per label in 20 train rows.
    counts = {lbl: sum(r["gold_answer"] == lbl for r in train_rows) for lbl in "ABCDE"}
    assert counts == dict.fromkeys("ABCDE", 4)
    assert "Options:\nA." in train_rows[0]["question"]


def test_manifest_roundtrip(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    raw_val = [_row(10000 + i) for i in range(10)]
    raw_train = [_row(i) for i in range(6800)]
    manifest_path = tmp_path / "v1.manifest.json"
    out1 = tmp_path / "out1"
    manifest, _ = mod.write_manifest(raw_train, raw_val, out1, manifest_path, None)

    out2 = tmp_path / "out2"
    mod.prepare(raw_train, raw_val, out2, manifest)
    for name in ("train", "validation", "calibration", "test"):
        assert (out1 / f"{name}.jsonl").read_bytes() == (out2 / f"{name}.jsonl").read_bytes()
