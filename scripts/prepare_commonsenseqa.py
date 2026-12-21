"""Reproduce the pinned CommonsenseQA splits from local JSONL without network."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vbl_tasks import normalize_choice_answer

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
TRAIN_COUNT = 6000
VALIDATION_COUNT = 700
DEVELOPMENT_COUNT = 64
EXPECTED_LABELS = ("A", "B", "C", "D", "E")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm_question(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _sample_id(split: str, raw_id: str, index: int) -> str:
    # Hash prefix distributes answer strata uniformly when validation IDs are sorted
    # for the 4/7 selection vs 3/7 replay partition in vbl_experiments.protocol.
    tag = hashlib.sha256(f"csqa:{split}:{raw_id}:{index}".encode()).hexdigest()[:8]
    return f"csqa-{tag}-{index:05d}"


def _format_question(row: dict[str, Any]) -> str:
    stem = str(row["question"]).strip()
    choices = row["choices"]
    labels = tuple(str(x).strip().upper() for x in choices["label"])
    texts = [str(x).strip() for x in choices["text"]]
    if not stem or labels != EXPECTED_LABELS or len(texts) != 5 or any(not t for t in texts):
        raise ValueError(f"invalid CommonsenseQA choices for id={row.get('id')!r}")
    lines = [stem, "", "Options:"]
    lines.extend(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
    return "\n".join(lines)


def build_records(
    raw_train: list[dict[str, Any]],
    raw_validation: list[dict[str, Any]],
    *,
    seed: int = SPLIT_SEED,
    train_count: int = TRAIN_COUNT,
    validation_count: int = VALIDATION_COUNT,
    development_count: int = DEVELOPMENT_COUNT,
) -> tuple[dict[str, bytes], dict[str, int]]:
    test_records: list[dict[str, Any]] = []
    test_questions: set[str] = set()
    for i, row in enumerate(raw_validation):
        question = _format_question(row)
        answer = normalize_choice_answer(str(row.get("answerKey", "")), EXPECTED_LABELS)
        if answer is None:
            raise ValueError(f"invalid test answerKey at row {i}")
        q_norm = _norm_question(question)
        if q_norm in test_questions:
            raise ValueError(f"duplicate test question at row {i}")
        test_questions.add(q_norm)
        raw_id = str(row["id"]).strip()
        test_records.append(
            {
                "problem_id": f"csqa-val-{i:04d}-{raw_id[:8]}",
                "source_id": raw_id,
                "question": question,
                "gold_answer": answer,
                "question_concept": str(row.get("question_concept", "")).strip(),
                "source_split": "validation",
                "partition": "test",
            }
        )

    clean_pool: list[dict[str, Any]] = []
    seen_train: set[str] = set()
    dropped_invalid = 0
    dropped_overlap = 0
    dropped_duplicate = 0
    for i, row in enumerate(raw_train):
        try:
            question = _format_question(row)
        except ValueError:
            dropped_invalid += 1
            continue
        answer = normalize_choice_answer(str(row.get("answerKey", "")), EXPECTED_LABELS)
        if answer is None:
            dropped_invalid += 1
            continue
        q_norm = _norm_question(question)
        if q_norm in test_questions:
            dropped_overlap += 1
            continue
        if q_norm in seen_train:
            dropped_duplicate += 1
            continue
        seen_train.add(q_norm)
        raw_id = str(row["id"]).strip()
        clean_pool.append(
            {
                "problem_id": _sample_id("train", raw_id, i),
                "source_id": raw_id,
                "question": question,
                "gold_answer": answer,
                "question_concept": str(row.get("question_concept", "")).strip(),
                "source_split": "train",
            }
        )

    total_clean = len(clean_pool)
    if total_clean < train_count + validation_count + development_count + 1:
        raise ValueError(f"clean training pool too small: {total_clean}")

    # Deterministic stratified round-robin ordering across answerKey (A..E).
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_pool:
        by_label[rec["gold_answer"]].append(rec)
    for key in sorted(by_label):
        rng.shuffle(by_label[key])

    keys = sorted(by_label)
    ordered: list[dict[str, Any]] = []
    remaining = {k: len(by_label[k]) for k in keys}
    consumed = dict.fromkeys(keys, 0)
    for step in range(1, total_clean + 1):
        best_key = max(
            (k for k in keys if consumed[k] < remaining[k]),
            key=lambda k: (remaining[k] / total_clean) * step - consumed[k],
        )
        ordered.append(by_label[best_key][consumed[best_key]])
        consumed[best_key] += 1

    val_end = train_count + validation_count
    train_rows = [{**r, "partition": "train"} for r in ordered[:train_count]]
    val_rows = [{**r, "partition": "validation"} for r in ordered[train_count:val_end]]
    cal_rows = [{**r, "partition": "calibration"} for r in ordered[val_end:]]

    def encode(rows: list[dict[str, Any]]) -> bytes:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")

    files = {
        "train": encode(train_rows),
        "validation": encode(val_rows),
        "calibration": encode(cal_rows),
        "test": encode(test_records),
    }
    stats = {
        "clean_pool": total_clean,
        "dropped_invalid": dropped_invalid,
        "dropped_test_overlap": dropped_overlap,
        "dropped_internal_duplicate": dropped_duplicate,
        "train": len(train_rows),
        "validation": len(val_rows),
        "calibration_total": len(cal_rows),
        "development": development_count,
        "calibration": len(cal_rows) - development_count,
        "test": len(test_records),
    }
    return files, stats


def prepare(
    raw_train: list[dict[str, Any]],
    raw_validation: list[dict[str, Any]],
    target: Path,
    manifest: dict[str, Any],
) -> dict[str, int]:
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    splits = manifest["splits"]
    files, stats = build_records(
        raw_train,
        raw_validation,
        seed=manifest["split_seed"],
        train_count=splits["train"]["samples"],
        validation_count=splits["validation"]["samples"],
        development_count=splits["development"]["samples"],
    )
    if (
        stats["calibration_total"] != splits["calibration"]["source_samples"]
        or stats["test"] != splits["test"]["samples"]
    ):
        raise ValueError("wrong raw dataset size")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "verified"
        staging.mkdir()
        for name in ("train", "validation", "calibration", "test"):
            data = files[name]
            spec = splits[name]
            if hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"{name} digest mismatch, verify raw revision and row order")
            (staging / spec["file"]).write_bytes(data)
        staging.rename(target)
    return stats


def write_manifest(
    raw_train: list[dict[str, Any]],
    raw_validation: list[dict[str, Any]],
    target: Path,
    manifest_path: Path,
    upstream_path: Path | None,
) -> tuple[dict[str, Any], dict[str, int]]:
    from vbl_datasets import Batch, JsonlAdapter
    from vbl_experiments.dataset import questions
    from vbl_experiments.protocol import partition, training_identity

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    files, stats = build_records(raw_train, raw_validation)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "staged"
        staging.mkdir()
        for name, data in files.items():
            (staging / f"{name}.jsonl").write_bytes(data)
        staging.rename(target)

    fields = dict(
        id_field="problem_id",
        input_fields={"question": "question"},
        answer_field="gold_answer",
    )
    index = {}
    for split in ("train", "validation"):
        samples = list(
            JsonlAdapter(
                target / f"{split}.jsonl",
                dataset_id="tau/commonsense_qa-train-v1",
                split=split,
                **fields,
            )
        )
        index[split] = questions([Batch(tuple(samples))])
    tid = training_identity(index, partition(index))

    upstream = json.loads(upstream_path.read_text(encoding="utf-8")) if upstream_path else {}
    upstream.pop("sample_train_0", None)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = {
        "version": "v1",
        "source": upstream,
        "split_seed": SPLIT_SEED,
        "cleaning": {
            "clean_pool": stats["clean_pool"],
            "dropped_invalid": stats["dropped_invalid"],
            "dropped_test_overlap": stats["dropped_test_overlap"],
            "dropped_internal_duplicate": stats["dropped_internal_duplicate"],
        },
        "splits": {
            "train": {
                "file": "train.jsonl",
                "samples": stats["train"],
                "sha256": digests["train"],
            },
            "validation": {
                "file": "validation.jsonl",
                "samples": stats["validation"],
                "sha256": digests["validation"],
            },
            "calibration": {
                "file": "calibration.jsonl",
                "samples": stats["calibration"],
                "sha256": digests["calibration"],
                "offset": stats["development"],
                "source_samples": stats["calibration_total"],
            },
            "test": {
                "file": "test.jsonl",
                "samples": stats["test"],
                "sha256": digests["test"],
            },
            "development": {
                "file": "calibration.jsonl",
                "samples": stats["development"],
                "sha256": digests["calibration"],
                "source_samples": stats["calibration_total"],
            },
        },
        "training_identity": tid,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/commonsenseqa/raw/train.jsonl")
    parser.add_argument(
        "--validation", type=Path, default=ROOT / "data/commonsenseqa/raw/validation.jsonl"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data/commonsenseqa/processed/v1")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/datasets/commonsenseqa/v1.manifest.json"
    )
    parser.add_argument(
        "--upstream", type=Path, default=ROOT / "data/commonsenseqa/raw/upstream.json"
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="generate and freeze a new manifest instead of verifying an existing one",
    )
    args = parser.parse_args()
    raw_train = read_jsonl(args.train)
    raw_validation = read_jsonl(args.validation)
    if args.write_manifest:
        upstream = args.upstream if args.upstream.exists() else None
        manifest, stats = write_manifest(
            raw_train, raw_validation, args.output, args.manifest, upstream
        )
        print("Wrote manifest:", args.manifest)
        print("Stats:", json.dumps(stats, ensure_ascii=False))
        print("training_identity:", manifest["training_identity"])
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prepare(raw_train, raw_validation, args.output, manifest)
    print("Verified all four files:", args.output)


if __name__ == "__main__":
    main()
