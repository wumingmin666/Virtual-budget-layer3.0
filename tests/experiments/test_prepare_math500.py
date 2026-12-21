import hashlib

import pytest

from scripts.prepare_math500 import build_records, prepare, read_jsonl
from vbl_experiments.config import component_config
from vbl_experiments.manifest import ROOT, read


def test_prepare_math500_dedup_and_verified_publish(tmp_path):
    raw_test = [
        {
            "unique_id": "test/algebra/1.json",
            "problem": "Solve x + 1 = 2.",
            "answer": "1",
            "solution": r"Thus $x = \boxed{1}$.",
            "subject": "Algebra",
            "level": 1,
        }
    ]
    raw_train = [
        # Overlap with test (should be dropped)
        {
            "problem": "  solve   x + 1 = 2. ",
            "solution": r"$\boxed{1}$",
            "subject_config": "algebra",
            "subject_index": 0,
            "level": "Level 1",
        },
        # Invalid empty box (should be dropped)
        {
            "problem": "Broken problem.",
            "solution": r"No answer $\boxed{}$.",
            "subject_config": "number_theory",
            "subject_index": 0,
            "level": "Level 5",
        },
        # Clean unique rows (5 rows -> 2 train, 1 validation, 2 calibration: 1 dev + 1 cal)
        *[
            {
                "problem": f"Compute {i} + {i}.",
                "solution": rf"So $\boxed{{{2 * i}}}$.",
                "subject_config": "algebra" if i % 2 == 0 else "geometry",
                "subject_index": i,
                "level": f"Level {(i % 5) + 1}",
            }
            for i in range(1, 6)
        ],
        # Internal duplicate of row 1 (should be dropped)
        {
            "problem": "Compute 1 + 1.",
            "solution": r"$\boxed{2}$",
            "subject_config": "algebra",
            "subject_index": 99,
            "level": "Level 1",
        },
    ]

    files, stats = build_records(
        raw_train, raw_test, seed=42, train_count=2, validation_count=1, development_count=1
    )
    assert stats["clean_pool"] == 5
    assert stats["dropped_test_overlap"] == 1
    assert stats["dropped_invalid_boxed"] == 1
    assert stats["dropped_internal_duplicate"] == 1

    digests = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    manifest = {
        "split_seed": 42,
        "splits": {
            "train": {"file": "train.jsonl", "samples": 2, "sha256": digests["train"]},
            "validation": {
                "file": "validation.jsonl",
                "samples": 1,
                "sha256": digests["validation"],
            },
            "calibration": {
                "file": "calibration.jsonl",
                "samples": 1,
                "offset": 1,
                "source_samples": 2,
                "sha256": digests["calibration"],
            },
            "development": {
                "file": "calibration.jsonl",
                "samples": 1,
                "source_samples": 2,
                "sha256": digests["calibration"],
            },
            "test": {"file": "test.jsonl", "samples": 1, "sha256": digests["test"]},
        },
    }
    output = tmp_path / "processed"
    with pytest.raises(ValueError, match="digest"):
        prepare(raw_train, [{**raw_test[0], "answer": "2"}], output, manifest)
    assert not output.exists()

    prepare(raw_train, raw_test, output, manifest)
    assert len(read_jsonl(output / "train.jsonl")) == 2
    assert len(read_jsonl(output / "validation.jsonl")) == 1
    assert len(read_jsonl(output / "calibration.jsonl")) == 2
    assert read_jsonl(output / "test.jsonl")[0]["problem_id"] == "test/algebra/1.json"

    with pytest.raises(FileExistsError):
        prepare(raw_train, raw_test, output, manifest)


def test_math500_dataset_config_and_manifest_consistency():
    ds = component_config("datasets", "math500")
    manifest = read(ROOT / "configs/datasets" / ds["manifest"])
    assert ds["format"] == "jsonl"
    assert manifest["version"] == ds["version"] == "v1"
    splits = manifest["splits"]
    assert splits["test"]["samples"] == 500
    assert splits["train"]["samples"] == 6000
    assert splits["validation"]["samples"] == 700
    assert splits["development"]["samples"] == 64
    assert splits["calibration"]["offset"] == 64
    assert (
        splits["development"]["samples"] + splits["calibration"]["samples"]
        == splits["calibration"]["source_samples"]
        == 797
    )
    assert manifest["training_identity"]["train_count"] == 6000
    assert manifest["training_identity"]["validation_count"] == 700
