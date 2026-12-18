"""Method-private, resumable batches of answer observations and supervision."""

import json
from contextlib import nullcontext

from ..manifest import digest, fingerprint, read
from ..storage import bind, commit, writer


def cached_batches(context, name, key, rows, compute):
    meta = context.meta
    size = context.batch_size
    spec = dict(
        rule=key,
        draws=meta["samples_per_question"],
        cap=meta["hard_cap"],
        ids=[r["sample_id"] for r in rows],
        batch_size=size,
    )
    folder, identity = context.location("derived", name, spec)
    hit = folder.exists()
    work = folder if hit else folder.with_name("." + folder.name + ".pending")
    if work.is_symlink() or any(f.is_symlink() for f in work.rglob("*")):
        raise ValueError("invalid private staging area")
    with nullcontext() if hit else writer(folder):
        if hit:
            manifest = read(folder / "manifest.json")
            if manifest.get("identity") != identity or read(folder / "identity.json") != identity:
                raise ValueError("changed private cache")
        else:
            work.mkdir(exist_ok=True)
            bind(work / "identity.json", identity)
        files = {}
        # Workflow requires a homogeneous split, including the final short training batch.
        cut = 0 if context.replay else meta["train_count"]
        ranges = [(0, cut), (cut, len(rows))]
        for i, stop in ((i, end) for start, end in ranges for i in range(start, end, size)):
            batch = rows[i : min(i + size, stop)]
            path = work / f"{i:06d}.json"
            marker = path.with_suffix(".sha256")
            if not hit and not marker.exists():
                values = compute(batch)
                if len(values) != len(batch):
                    raise ValueError("missing private annotations")
                payload = [
                    dict(sample_id=r["sample_id"], values=v)
                    for r, v in zip(batch, values, strict=True)
                ]
                commit(path, json.dumps(payload, ensure_ascii=False, allow_nan=False))
                commit(marker, digest(path))
            checksum = digest(path)
            if checksum != marker.read_text() or (
                hit and checksum != manifest["files"].get(path.name)
            ):
                raise ValueError("changed private annotation batch")
            files[path.name] = checksum
            entries = read(path)
            if [e["sample_id"] for e in entries] != [r["sample_id"] for r in batch]:
                raise ValueError("wrong private question order")
            yield batch, [e["values"] for e in entries]
        receipt = dict(identity=identity, files=files)
        if hit:
            if receipt != manifest:
                raise ValueError("changed private manifest")
        else:
            commit(work / "manifest.json", json.dumps(receipt, indent=2))
            work.rename(folder)
    meta["caches"][name] = dict(id=folder.name, sha256=fingerprint(receipt), hit=hit)
    print(name, "reused" if hit else "created", folder, flush=True)
