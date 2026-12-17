import hashlib

import pytest

from scripts.prepare_gsm8k import encode, prepare, read_rows


def test_raw_files_and_verified_publish(tmp_path):
    raw = tmp_path / "train.jsonl"
    raw.write_text('{"question":"  两题 ","answer":" step\\n#### 1,234 "}\n' * 3, encoding="utf-8")
    train = read_rows(raw)
    test = [dict(question="test", answer="#### 0")]
    splits = {}
    for key, i in (("train", 1), ("validation", 0), ("calibration", 2), ("test", 0)):
        data = encode(
            test if key == "test" else train, [i], "test" if key == "test" else "train", key
        )
        splits[key] = dict(samples=1, file=key + ".jsonl", sha256=hashlib.sha256(data).hexdigest())
    splits["calibration"]["source_samples"] = 1
    manifest = dict(splits=splits, split_seed=42)
    output = tmp_path / "processed"
    with pytest.raises(ValueError, match="size"):
        prepare(train[:-1], test, output, manifest)
    with pytest.raises(ValueError, match="digest"):
        prepare(train, [dict(question="changed", answer="#### 1")], output, manifest)
    assert not output.exists()
    prepare(train, test, output, manifest)
    assert list(read_rows(output / "train.jsonl")) == [
        dict(
            problem_id="gsm8k-train-00001",
            question="两题",
            answer_text="step\n#### 1,234",
            gold_answer="1234",
            source_split="train",
            partition="train",
        )
    ]
    with pytest.raises(FileExistsError):
        prepare(train, test, output, manifest)
