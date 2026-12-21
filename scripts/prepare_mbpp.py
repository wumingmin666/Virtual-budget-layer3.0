"""Reproduce the pinned MBPP sanitized splits from local JSONL without network."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from vbl_evaluation import CodeExecutionScorer
from vbl_tasks import AnswerResolution

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_COUNT = 4
CALIBRATION_COUNT = 3


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _norm_question(text: str) -> str:
    return " ".join(str(text).casefold().split())


def _sample_id(split: str, task_id: int) -> str:
    # Hash prefix distributes task IDs uniformly when validation IDs are sorted
    # for the 4/7 selection vs 3/7 replay partition in vbl_experiments.protocol.
    tag = hashlib.sha256(f"mbpp-sanitized:{split}:{task_id}".encode()).hexdigest()[:8]
    return f"mbpp-{tag}-{task_id:04d}"


def _format_question(prompt: str, test_imports: list[str], test_list: list[str]) -> str:
    lines = [prompt.strip()]
    imports = [str(x).strip() for x in test_imports if str(x).strip()]
    tests = [str(x).strip() for x in test_list if str(x).strip()]
    lines.append("")
    lines.append("Your code should pass these tests:")
    if imports:
        lines.extend(imports)
    lines.extend(tests)
    return "\n".join(lines)


def _format_reference(test_imports: list[str], test_list: list[str]) -> str:
    setup = "\n".join(str(x).strip() for x in test_imports if str(x).strip())
    tests = [str(x).strip() for x in test_list if str(x).strip()]
    return json.dumps({"setup": setup, "tests": tests}, ensure_ascii=False, sort_keys=True)


def build_records(
    raw_splits: dict[str, list[dict[str, Any]]],
    *,
    development_count: int = DEVELOPMENT_COUNT,
    verify_solutions: bool = True,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    scorer = CodeExecutionScorer(timeout_seconds=5.0, memory_limit_mb=1024)
    seen_ids: set[int] = set()
    seen_questions: set[str] = set()
    converted: dict[str, list[dict[str, Any]]] = {}
    verified_passed = 0
    verified_failed: list[int] = []

    for split_name in ("test", "validation", "train", "prompt"):
        rows = raw_splits.get(split_name)
        if not rows:
            raise ValueError(f"missing raw split: {split_name}")
        out_rows: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            task_id = int(row["task_id"])
            if task_id in seen_ids:
                raise ValueError(f"duplicate task_id {task_id} in {split_name}:{idx}")
            seen_ids.add(task_id)

            prompt = str(row["prompt"]).strip()
            code = str(row["code"]).strip()
            test_imports = list(row.get("test_imports") or [])
            test_list = [str(t).strip() for t in (row.get("test_list") or []) if str(t).strip()]
            if not prompt or not code or not test_list:
                raise ValueError(f"incomplete MBPP record task_id={task_id}")

            question = _format_question(prompt, test_imports, test_list)
            q_norm = _norm_question(question)
            if q_norm in seen_questions:
                raise ValueError(f"duplicate question for task_id={task_id}")
            seen_questions.add(q_norm)

            reference = _format_reference(test_imports, test_list)
            if not scorer.can_score_reference(reference):
                raise ValueError(f"unscorable MBPP test_list for task_id={task_id}")

            if verify_solutions:
                ans = AnswerResolution(True, "valid", code, "reference", code, code)
                judgment = scorer.score(ans, reference)
                if judgment.correct is True:
                    verified_passed += 1
                else:
                    verified_failed.append(task_id)

            out_rows.append(
                {
                    "problem_id": _sample_id(split_name, task_id),
                    "task_id": task_id,
                    "question": question,
                    "gold_answer": reference,
                    "solution": code,
                    "source_split": split_name,
                    "partition": "calibration" if split_name == "prompt" else split_name,
                }
            )
        converted[split_name] = out_rows

    prompt_rows = converted["prompt"]
    if len(prompt_rows) <= development_count:
        raise ValueError(f"prompt split too small ({len(prompt_rows)}) for dev={development_count}")

    def encode(rows: list[dict[str, Any]]) -> bytes:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")

    files = {
        "train": encode(converted["train"]),
        "validation": encode(converted["validation"]),
        "calibration": encode(prompt_rows),
        "test": encode(converted["test"]),
    }
    stats: dict[str, Any] = {
        "train": len(converted["train"]),
        "validation": len(converted["validation"]),
        "calibration_total": len(prompt_rows),
        "development": development_count,
        "calibration": len(prompt_rows) - development_count,
        "test": len(converted["test"]),
        "reference_verified_passed": verified_passed,
        "reference_verified_failed_ids": verified_failed,
    }
    return files, stats


def prepare(
    raw_splits: dict[str, list[dict[str, Any]]],
    target: Path,
    manifest: dict[str, Any],
    *,
    verify_solutions: bool = False,
) -> dict[str, Any]:
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    splits = manifest["splits"]
    files, stats = build_records(
        raw_splits,
        development_count=splits["development"]["samples"],
        verify_solutions=verify_solutions,
    )
    if (
        stats["train"] != splits["train"]["samples"]
        or stats["validation"] != splits["validation"]["samples"]
        or stats["calibration_total"] != splits["calibration"]["source_samples"]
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
    raw_splits: dict[str, list[dict[str, Any]]],
    target: Path,
    manifest_path: Path,
    upstream_path: Path | None,
    *,
    verify_solutions: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from vbl_datasets import Batch, JsonlAdapter
    from vbl_experiments.dataset import questions
    from vbl_experiments.protocol import partition, training_identity

    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    files, stats = build_records(raw_splits, verify_solutions=verify_solutions)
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
        solution_field="solution",
    )
    index = {}
    for split in ("train", "validation"):
        samples = list(
            JsonlAdapter(
                target / f"{split}.jsonl",
                dataset_id="mbpp-sanitized-train-v1",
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
        "prompt_exposure": "all_test_list",
        "reference_verification": {
            "passed": stats["reference_verified_passed"],
            "failed_task_ids": stats["reference_verified_failed_ids"],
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
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/mbpp/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/mbpp/processed/v1")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/datasets/mbpp/v1.manifest.json"
    )
    parser.add_argument("--upstream", type=Path, default=ROOT / "data/mbpp/raw/upstream.json")
    parser.add_argument("--skip-verify-solutions", action="store_true")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="generate and freeze a new manifest instead of verifying an existing one",
    )
    args = parser.parse_args()
    raw_splits = {
        name: read_jsonl(args.raw_dir / f"{name}.jsonl")
        for name in ("train", "validation", "prompt", "test")
    }
    if args.write_manifest:
        upstream = args.upstream if args.upstream.exists() else None
        manifest, stats = write_manifest(
            raw_splits,
            args.output,
            args.manifest,
            upstream,
            verify_solutions=not args.skip_verify_solutions,
        )
        print("Wrote manifest:", args.manifest)
        print("Stats:", json.dumps(stats, ensure_ascii=False))
        print("training_identity:", manifest["training_identity"])
        return
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prepare(raw_splits, args.output, manifest, verify_solutions=not args.skip_verify_solutions)
    print("Verified all four files:", args.output)


if __name__ == "__main__":
    main()
