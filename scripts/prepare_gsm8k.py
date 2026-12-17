"""Reproduce the pinned GSM8K files from local Parquet or JSONL, without network access."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    if path.suffix != ".parquet":
        raise ValueError("expected raw JSONL or Parquet")
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=["question", "answer"]).to_pylist()


def encode(rows, indices, source, partition):
    data = bytearray()
    for i in indices:
        row = rows[i]
        answer = row["answer"].strip()
        _, marker, gold = answer.rpartition("####")
        if not marker or not gold.strip():
            raise ValueError(f"missing gold answer: {source} row {i}")
        record = dict(
            problem_id=f"gsm8k-{source}-{i:05d}",
            question=row["question"].strip(),
            answer_text=answer,
            gold_answer=gold.strip().replace(",", ""),
            source_split=source,
            partition=partition,
        )
        data.extend((json.dumps(record, ensure_ascii=False) + "\n").encode())
    return bytes(data)


def prepare(train, test, target, manifest):
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"refusing to replace {target}")
    splits = manifest["splits"]
    order = list(range(len(train)))
    random.Random(manifest["split_seed"]).shuffle(order)
    a = splits["train"]["samples"]
    b = a + splits["validation"]["samples"]
    if (
        len(train) != b + splits["calibration"]["source_samples"]
        or len(test) != splits["test"]["samples"]
    ):
        raise ValueError("wrong raw dataset size")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "verified"
        staging.mkdir()
        for name, indices in (
            ("train", order[:a]),
            ("validation", order[a:b]),
            ("calibration", order[b:]),
            ("test", range(len(test))),
        ):
            data = (
                encode(test, indices, "test", name)
                if name == "test"
                else encode(train, indices, "train", name)
            )
            spec = splits[name]
            if hashlib.sha256(data).hexdigest() != spec["sha256"]:
                raise ValueError(f"{name} digest mismatch, verify raw revision and row order")
            (staging / spec["file"]).write_bytes(data)
        staging.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "data/gsm8k/processed/v1")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "configs/datasets/gsm8k/v1.manifest.json").read_text())
    prepare(read_rows(args.train), read_rows(args.test), args.output, manifest)
    print("Verified all four files:", args.output)


if __name__ == "__main__":
    main()
