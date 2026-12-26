"""Unit tests for deterministic MMLU-Pro preparation and manifest verification."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location(
        "prepare_mmlu_pro", ROOT / "scripts/prepare_mmlu_pro.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(idx: int, cat: str, num_options: int = 10) -> dict[str, object]:
    labels = list("ABCDEFGHIJ")[:num_options]
    ans_idx = idx % num_options
    return {
        "question_id": idx,
        "question": f"Sample MMLU-Pro {cat} question number {idx}?",
        "options": [f"opt-{lbl}-{idx}" for lbl in labels],
        "answer": labels[ans_idx],
        "answer_index": ans_idx,
        "cot_content": "",
        "category": cat,
        "src": "test-src",
    }


def test_build_records_dedup_stratified_variable_options() -> None:
    mod = _load_prepare_module()
    cats = ["law", "physics", "history", "biology"]
    raw_rows = [_row(i, cats[i % 4], num_options=4 if i % 7 == 0 else 10) for i in range(80)]
    # Add one duplicate and one invalid row (answer_index mismatch).
    raw_rows.append(dict(raw_rows[0]))
    bad = _row(999, "law", num_options=4)
    bad["answer"] = "J"
    raw_rows.append(bad)

    files1, stats1 = mod.build_records(
        raw_rows, test_count=12, train_count=24, validation_count=12, development_count=4
    )
    files2, stats2 = mod.build_records(
        raw_rows, test_count=12, train_count=24, validation_count=12, development_count=4
    )
    assert files1 == files2
    assert stats1 == stats2
    assert stats1["dropped_invalid"] == 1
    assert stats1["dropped_internal_duplicate"] == 1
    assert stats1["test"] == 12
    assert stats1["train"] == 24
    assert stats1["validation"] == 12
    assert stats1["development"] == 4
    assert stats1["calibration"] == 28

    test_rows = [json.loads(line) for line in files1["test"].decode("utf-8").splitlines()]
    counts = {c: sum(r["category"] == c for r in test_rows) for c in cats}
    assert counts == dict.fromkeys(cats, 3)
    assert "Options:\nA." in test_rows[0]["question"]


def test_manifest_roundtrip(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    cats = ["math", "law", "physics", "history", "biology"]
    raw_rows = [_row(i, cats[i % len(cats)], num_options=10) for i in range(3000)]
    manifest_path = tmp_path / "v1.manifest.json"
    out1 = tmp_path / "out1"
    manifest, _ = mod.write_manifest(raw_rows, out1, manifest_path, None)

    out2 = tmp_path / "out2"
    mod.prepare(raw_rows, out2, manifest)
    for name in ("train", "validation", "calibration", "test"):
        assert (out1 / f"{name}.jsonl").read_bytes() == (out2 / f"{name}.jsonl").read_bytes()
