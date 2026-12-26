"""Reproduce the pinned MMLU-Pro splits from local JSONL without network."""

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
TEST_COUNT = 500
TRAIN_COUNT = 2000
VALIDATION_COUNT = 350
DEVELOPMENT_COUNT = 64
ALL_LABELS = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm_question(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _sample_id(split: str, raw_id: str, index: int) -> str:
    # Hash prefix distributes category/answer strata uniformly when validation IDs are sorted
    # for the 4/7 selection vs 3/7 replay partition in vbl_experiments.protocol.
    tag = hashlib.sha256(f"mmlupro:{split}:{raw_id}:{index}".encode()).hexdigest()[:8]
    return f"mmlupro-{tag}-{index:05d}"


def _format_question(row: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    stem = str(row.get("question", "")).strip()
    options = row.get("options")
    if (
        not stem
        or not isinstance(options, list)
        or not (2 <= len(options) <= len(ALL_LABELS))
    ):
        raise ValueError(f"invalid MMLU-Pro options for question_id={row.get('question_id')!r}")
    texts = [str(x).strip() for x in options]
    if any(not t for t in texts):
        raise ValueError(f"empty MMLU-Pro option for question_id={row.get('question_id')!r}")
    labels = ALL_LABELS[: len(texts)]
    lines = [stem, "", "Options:"]
    lines.extend(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
    return "\n".join(lines), labels


def build_records(
    raw_rows: list[dict[str, Any]],
    *,
    seed: int = SPLIT_SEED,
    test_count: int = TEST_COUNT,
    train_count: int = TRAIN_COUNT,
    validation_count: int = VALIDATION_COUNT,
    development_count: int = DEVELOPMENT_COUNT,
) -> tuple[dict[str, bytes], dict[str, int]]:
    clean_pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    dropped_invalid = 0
    dropped_duplicate = 0

    for i, row in enumerate(raw_rows):
        try:
            question, labels = _format_question(row)
        except ValueError:
            dropped_invalid += 1
            continue
        answer = normalize_choice_answer(str(row.get("answer", "")), labels)
        if answer is None:
            dropped_invalid += 1
            continue
        ans_idx = row.get("answer_index")
        if ans_idx is not None and (
            not isinstance(ans_idx, int)
            or not (0 <= ans_idx < len(labels))
            or labels[ans_idx] != answer
        ):
            dropped_invalid += 1
            continue
        q_norm = _norm_question(question)
        if q_norm in seen:
            dropped_duplicate += 1
            continue
        seen.add(q_norm)
        raw_id = str(row.get("question_id", i)).strip()
        category = str(row.get("category", "other")).strip() or "other"
        clean_pool.append(
            {
                "raw_id": raw_id,
                "raw_index": i,
                "question": question,
                "gold_answer": answer,
                "category": category,
                "num_options": len(labels),
                "src": str(row.get("src", "")).strip(),
                "source_split": "test",
            }
        )

    total_clean = len(clean_pool)
    required = test_count + train_count + validation_count + development_count + 1
    if total_clean < required:
        raise ValueError(f"clean MMLU-Pro pool too small: {total_clean} < {required}")

    # Deterministic stratified round-robin ordering across all categories.
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_pool:
        by_cat[rec["category"]].append(rec)
    for key in sorted(by_cat):
        rng.shuffle(by_cat[key])

    keys = sorted(by_cat)
    ordered: list[dict[str, Any]] = []
    remaining = {k: len(by_cat[k]) for k in keys}
    consumed = dict.fromkeys(keys, 0)
    for step in range(1, total_clean + 1):
        best_key = max(
            (k for k in keys if consumed[k] < remaining[k]),
            key=lambda k: (remaining[k] / total_clean) * step - consumed[k],
        )
        ordered.append(by_cat[best_key][consumed[best_key]])
        consumed[best_key] += 1

    def materialize(rows: list[dict[str, Any]], partition: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, rec in enumerate(rows):
            pid = (
                f"mmlupro-test-{idx:04d}-{rec['raw_id']}"
                if partition == "test"
                else _sample_id(partition, rec["raw_id"], rec["raw_index"])
            )
            out.append(
                {
                    "problem_id": pid,
                    "source_id": rec["raw_id"],
                    "question": rec["question"],
                    "gold_answer": rec["gold_answer"],
                    "category": rec["category"],
                    "num_options": rec["num_options"],
                    "src": rec["src"],
                    "source_split": rec["source_split"],
                    "partition": partition,
                }
            )
        return out

    test_end = test_count
    train_end = test_end + train_count
    val_end = train_end + validation_count

    test_rows = materialize(ordered[:test_end], "test")
    train_rows = materialize(ordered[test_end:train_end], "train")
    val_rows = materialize(ordered[train_end:val_end], "validation")
    cal_rows = materialize(ordered[val_end:], "calibration")

    def encode(rows: list[dict[str, Any]]) -> bytes:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")

    files = {
        "train": encode(train_rows),
        "validation": encode(val_rows),
        "calibration": encode(cal_rows),
        "test": encode(test_rows),
    }
    stats = {
        "clean_pool": total_clean,
        "dropped_invalid": dropped_invalid,
        "dropped_internal_duplicate": dropped_duplicate,
        "train": len(train_rows),
        "validation": len(val_rows),
        "calibration_total": len(cal_rows),
        "development": development_count,
        "calibration": len(cal_rows) - development_count,
        "test": len(test_rows),
    }
    return files, stats


def prepare(
    raw_rows: list[dict[str, Any]],
    target: Path,
    manifest: dict[str, Any],
) -> dict[str, int]:
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    splits = manifest["splits"]
    files, stats = build_records(
        raw_rows,
        seed=manifest["split_seed"],
        test_count=splits["test"]["samples"],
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
    raw_rows: list[dict[str, Any]],
    target: Path,
    manifest_path: Path,
    upstream_path: Path | None,
) -> tuple[dict[str, Any], dict[str, int]]:
    from vbl_datasets import Batch, JsonlAdapter
    from vbl_experiments.dataset import questions
    from vbl_experiments.protocol import partition, training_identity

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    files, stats = build_records(raw_rows)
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
                dataset_id="TIGER-Lab/MMLU-Pro-train-v1",
                split=split,
                **fields,
            )
        )
        index[split] = questions([Batch(tuple(samples))])
    tid = training_identity(index, partition(index))

    upstream = json.loads(upstream_path.read_text(encoding="utf-8")) if upstream_path else {}
    upstream.pop("sample_test_0", None)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = {
        "version": "v1",
        "source": upstream,
        "split_seed": SPLIT_SEED,
        "cleaning": {
            "clean_pool": stats["clean_pool"],
            "dropped_invalid": stats["dropped_invalid"],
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
    parser.add_argument("--raw", type=Path, default=ROOT / "data/mmlu_pro/raw/test.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/mmlu_pro/processed/v1")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/datasets/mmlu_pro/v1.manifest.json"
    )
    parser.add_argument(
        "--upstream", type=Path, default=ROOT / "data/mmlu_pro/raw/upstream.json"
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="generate and freeze a new manifest instead of verifying an existing one",
    )
    args = parser.parse_args()
    raw_rows = read_jsonl(args.raw)
    if args.write_manifest:
        upstream = args.upstream if args.upstream.exists() else None
        manifest, stats = write_manifest(raw_rows, args.output, args.manifest, upstream)
        print("Wrote manifest:", args.manifest)
        print("Stats:", json.dumps(stats, ensure_ascii=False))
        print("training_identity:", manifest["training_identity"])
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prepare(raw_rows, args.output, manifest)
    print("Verified all four files:", args.output)


if __name__ == "__main__":
    main()
