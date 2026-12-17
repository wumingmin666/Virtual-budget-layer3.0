"""Offline task orchestration. Method modules own the prediction target and training."""

from __future__ import annotations

import argparse
import json
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from vbl import VBLRuntime
from vbl_policies.registry import LEARNED

from ..config import generation_protocol, resolve
from ..dataset import batches_for
from ..execution import make_task
from ..manifest import ROOT, digest, fingerprint, model_files, read, write
from ..protocol import EDITION, publication, training_identity
from ..resources import add_paths, artifact, child, protect_output, roots
from ..runner import engine
from .sampling import questions
from .storage import bind, commit


def arguments(collecting):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--version", help="new output version")
    p.add_argument("--check", action="store_true")
    if collecting:
        p.add_argument("--engine", choices=["vbl", "native"], default="vbl")
        p.add_argument("--sequences", type=int, default=1152)
        p.add_argument("--memory", type=float, default=0.45)
        p.add_argument("--smoke", type=int, nargs=2, metavar=("TRAIN", "VALIDATION"))
    else:
        p.add_argument("--source-version")
    add_paths(p)
    args = p.parse_args()
    paths = roots(vars(args))
    cfg = resolve(args.config, paths, split="training")
    name = cfg["policy"]
    if name not in LEARNED or cfg["model"]["backend"] != "vllm":
        p.error("expected a learned policy and vllm configuration")
    params = read(child(ROOT / "configs/predictors", cfg["training"] + ".json"))
    if params["method_id"] != name or params["model"] != cfg["model_id"]:
        p.error("wrong model or training owner")
    cap = params["hard_cap"]
    if (
        cap <= 0
        or params["interval"] <= 0
        or cap % params["interval"]
        or params.get("samples_per_question", 1) < 1
    ):
        p.error("invalid prediction grid")
    cfg["workflow"]["reasoning_hard_cap"] = cap
    method = import_module("vbl_policies." + name + ".training")

    def folder(kind, ver=None):
        return protect_output(
            artifact(
                paths,
                kind,
                cfg["dataset_id"],
                cfg["model_id"],
                name,
                ver or args.version or cfg["version"],
            ),
            paths,
        )

    return args, cfg, params, method, folder


def inputs(cfg, counts):
    sets = {
        split: batches_for(spec, cfg["batch_size"], count)
        for (split, spec), count in zip(cfg["splits"].items(), counts, strict=True)
    }
    index = {s: questions(b) for s, b in sets.items()}
    if set(index["train"]["ids"]) & set(index["validation"]["ids"]):
        raise ValueError("train and validation overlap")
    return sets, index


def verify(folder, meta, index):
    records = {}
    for split, key in (("train", "dataset_sha256"), ("validation", "validation_sha256")):
        file = folder / (split + ".jsonl")
        if digest(file) != meta["source_hashes"][split]:
            raise ValueError(f"training artifact changed: {file}")
        with file.open() as f:
            rows = list(map(json.loads, f))
        if (
            meta[key] != index[split]["dataset_sha256"]
            or sorted(row["sample_id"] for row in rows) != index[split]["ids"]
        ):
            raise ValueError("wrong training question set")
        records[split] = rows
    return records


def collect_vbl(cfg, method, sets, folder, meta):
    backend, _ = engine(cfg, [])
    task = make_task(cfg)
    from .storage import collect_shards

    def sample(rt, part, stage, offset):
        method.collect_samples(
            rt,
            backend.model_adapter,
            task,
            cfg,
            part,
            stage,
            offset,
            meta["samples_per_question"],
            interval=meta["interval"],
        )

    with VBLRuntime(backend) as rt:
        collect_shards(sets, folder, meta, lambda *args: sample(rt, *args))


def validate_source(cfg, index, meta, smoke):
    actual = training_identity(index, meta["partition"])
    if not smoke and actual != cfg["training_identity"]:
        raise ValueError("training data differs from the frozen manifest")


def collect():
    started = time.perf_counter()
    args, cfg, params, method, folder = arguments(True)
    target = folder("trajectories")
    if args.smoke and target.resolve().is_relative_to(ROOT) and not args.check:
        raise ValueError("use --artifact-root outside the project for trial collection")
    counts = args.smoke or (params["train_count"], params["validation_count"])
    sets, index = inputs(cfg, counts)
    extra = method.collection_spec(cfg, params, index)
    if args.engine == "native" and not hasattr(method, "length_checker"):
        raise ValueError("method does not support native length collection")
    if args.sequences <= 0 or not 0 < args.memory < 1:
        raise ValueError("invalid native engine settings")
    validate_source(cfg, index, extra, bool(args.smoke))
    meta = dict(
        edition=EDITION,
        method_id=cfg["policy"],
        train_run_id=target.name,
        model_sha256=fingerprint(model_files(Path(cfg["model"]["path"]))),
        protocol=generation_protocol(cfg),
        seed=params["seed"],
        interval=params["interval"],
        hard_cap=params["hard_cap"],
        train_count=counts[0],
        validation_count=counts[1],
        dataset_sha256=index["train"]["dataset_sha256"],
        validation_sha256=index["validation"]["dataset_sha256"],
        dataset_version=cfg["splits"]["train"]["version"],
        dataset_id=cfg["dataset_id"],
        model_id=cfg["model_id"],
        smoke=bool(args.smoke),
        acquisition=dict(
            engine=args.engine,
            version=version("vllm"),
            max_num_seqs=args.sequences,
            memory=args.memory,
            batch_size=cfg["batch_size"],
            max_model_len=cfg["model"]["max_model_len"],
            prefix_caching=args.engine == "native",
        ),
        **extra,
    )
    print(target, counts, meta["acquisition"])
    if args.check:
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"choose an unused trajectory version: {target}")
    staging = target.with_name("." + target.name + ".pending")
    if staging.is_symlink() or any(f.is_symlink() for f in staging.rglob("*")):
        raise ValueError("invalid staging directory")
    if staging.exists() and not (staging / "acquisition.json").is_file():
        raise ValueError("unknown staging directory")
    staging.mkdir(parents=True, exist_ok=True)
    bind(staging / "acquisition.json", meta)
    bind(staging / "questions.json", index)
    if args.engine == "native":
        from .native import collect_native

        collect_native(args, cfg, make_task(cfg), sets, staging, meta, method.length_checker(meta))
    else:
        collect_vbl(cfg, method, sets, staging, meta)
    meta.update(
        source_hashes={s: digest(staging / (s + ".jsonl")) for s in sets},
        generation_seconds=time.perf_counter() - started,
    )
    verify(staging, meta, index)
    commit(staging / "source.json", json.dumps(meta, indent=2))
    staging.rename(target)
    # Temporary acquisition shards are redundant only after publishing a verified new version.
    # Leave legacy inputs and unrelated files alone.
    for split, batches in sets.items():
        for i in range(len(batches)):
            for suffix in ("jsonl", "sha256"):
                (target / "shards" / f"{split}-{i:03d}.{suffix}").unlink(missing_ok=True)


def train():
    started = time.perf_counter()
    args, cfg, params, method, folder = arguments(False)
    source = folder("trajectories", args.source_version)
    target = folder("predictors")
    meta = read(source / "source.json")
    if meta["smoke"] and target.resolve().is_relative_to(ROOT) and not args.check:
        raise ValueError("use --artifact-root outside the project for trial training")
    model_dir = Path(cfg["model"]["path"])
    if (
        meta.get("edition") != EDITION
        or meta["train_run_id"] != source.name
        or meta["dataset_id"] != cfg["dataset_id"]
        or meta["dataset_version"] != cfg["splits"]["train"]["version"]
        or meta["model_id"] != cfg["model_id"]
        or meta["seed"] != params["seed"]
        or meta["protocol"] != generation_protocol(cfg)
        or meta["method_id"] != cfg["policy"]
        or meta["model_sha256"] != fingerprint(model_files(model_dir))
        or meta["hard_cap"] != params["hard_cap"]
        or meta["interval"] != params["interval"]
    ):
        raise ValueError("source or training grid mismatch")
    _, index = inputs(cfg, (meta["train_count"], meta["validation_count"]))
    validate_source(cfg, index, meta, meta["smoke"])
    records = verify(source, meta, index)
    expected = method.collection_spec(cfg, params, index)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible training features or generation protocol")
    print("verified", source, "destination", target)
    if args.check:
        return
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"choose an unused predictor version: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="." + target.name + "-", dir=target.parent))
    meta["predictor_version"] = target.name
    meta["source_version"] = source.name
    meta["source_sha256"] = digest(source / "source.json")
    meta["training_protocol"] = generation_protocol(cfg)
    meta["dataset_version"] = cfg["splits"]["train"]["version"]
    meta["model_id"] = cfg["model_id"]
    meta["dataset_id"] = cfg["dataset_id"]
    features = folder("features", source.name)
    features.mkdir(parents=True, exist_ok=True)
    model, report = method.fit(work, records, meta, cfg, params, model_dir, index, features)
    write(work / "selection.json", report)
    meta["fit_seconds"] = time.perf_counter() - started
    write(work / "training_config.json", params)
    write(work / "predictor.json", dict(metadata=meta, model=model))
    write(work / "publication.json", publication(work))
    work.rename(target)
    print("published", target)
