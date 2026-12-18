"""Single-writer resumable shards. Readers see only complete immutable versions."""

import json
from pathlib import Path
from time import perf_counter

from ..manifest import digest
from ..storage import bind, commit, writer
from . import SCHEMA
from .config import SPLITS
from .reader import filename
from .schema import validate_row


def publish(target, plan, prompts, generate):
    """Commit each question batch before starting the next. Retain valid shards on error."""
    started = perf_counter()
    with writer(target):
        work = target.with_name(f".{target.name}.pending")
        if work.is_symlink() or any(f.is_symlink() for f in work.rglob("*")):
            raise ValueError("invalid staging directory")
        config = work / "collection_config.json"
        if work.exists() and not config.is_file():
            raise ValueError("unknown staging directory")
        work.mkdir(exist_ok=True)
        bind(config, plan)
        shards = work / "shards"
        shards.mkdir(exist_ok=True)
        staged: list[Path] = []
        release = work / "publication"
        release.mkdir(exist_ok=True)
        bind(release / config.name, plan)
        files = {config.name: digest(release / config.name)}
        start, end = plan["start"], plan["samples_per_question"]
        size = plan["acquisition"]["batch_size"]
        stats: dict[str, int | float] = dict(questions=0, new_draws=0, new_tokens=0, new_eos=0)
        for split in SPLITS:
            ids = list(prompts[split])
            output = release / filename(split, start)
            with output.open("w", encoding="utf-8") as stream:
                for i in range(0, len(ids), size):
                    keys = ids[i : i + size]
                    path = shards / f"{split}-{i:06d}.jsonl"
                    marker = path.with_suffix(".sha256")
                    staged.extend((path, marker))
                    if not marker.exists():
                        batch = {sid: prompts[split][sid] for sid in keys}
                        rows = generate(split, batch, start, end)
                        payload = "".join(
                            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                        )
                        commit(path, payload)
                    elif marker.read_text() != digest(path):
                        raise ValueError(f"changed completed shard: {path}")
                    data = path.read_text(encoding="utf-8")
                    for sid, line in zip(keys, data.rstrip("\n").split("\n"), strict=True):
                        row = json.loads(line)
                        validate_row(
                            row,
                            plan["protocol"],
                            split,
                            sid,
                            prompts[split][sid],
                            start,
                            end,
                            plan["save_text"],
                        )
                        stats["questions"] += 1
                        for d in row["draws"]:
                            stats["new_draws"] += 1
                            stats["new_tokens"] += d["length"]
                            stats["new_eos"] += int(d["eos"])
                    if not marker.exists():
                        commit(marker, digest(path))
                    stream.write(data)
                    print("COMMIT", split, i + len(keys), "/", len(ids), stats, flush=True)
            files[output.name] = digest(output)
        stats["trajectories"] = stats["questions"] * end
        stats["new_censored"] = stats["new_draws"] - stats["new_eos"]
        stats["attempt_seconds"] = perf_counter() - started
        commit(
            release / "manifest.json",
            json.dumps(dict(schema=SCHEMA, **plan, files=files, statistics=stats), indent=2),
        )
        if {p.name for p in release.iterdir()} != {*files, "manifest.json"}:
            raise ValueError("unexpected file in pending publication")
        release.rename(target)
        for path in staged:
            path.unlink()
        if not any(shards.iterdir()):
            shards.rmdir()
        config.unlink()
        if not any(work.iterdir()):
            work.rmdir()
