import json

from ..manifest import read


def commit(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def bind(path, value):
    if not path.exists():
        commit(path, json.dumps(value, indent=2))
    if read(path) != value:
        raise ValueError(f"incompatible previous run: {path}")


def collect_shards(sets, folder, meta, sample):
    """Resume at batch boundaries without advancing per-draw seeds twice."""
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ..manifest import digest

    offset = meta["seed"]
    shards = folder / "shards"
    shards.mkdir(exist_ok=True)
    for split, batches in sets.items():
        output = folder / f"{split}.jsonl"
        temp = output.with_suffix(".partial")
        with temp.open("w") as stream:
            for i, batch in enumerate(batches):
                ids = [x.sample_id for x in batch.inputs]
                f = shards / f"{split}-{i:03d}.jsonl"
                marker = f.with_suffix(".sha256")
                if not marker.exists():
                    with TemporaryDirectory(dir=shards) as tmp:
                        sample({split: [batch]}, Path(tmp), offset)
                        (Path(tmp) / output.name).replace(f)
                    commit(marker, digest(f))
                if digest(f) != marker.read_text():
                    raise ValueError(f"changed training shard {f}")
                content = f.read_text()
                if [json.loads(line)["sample_id"] for line in content.splitlines()] != ids:
                    raise ValueError(f"wrong question order {f}")
                stream.write(content)
                offset += len(ids) * meta["samples_per_question"]
        temp.replace(output)
