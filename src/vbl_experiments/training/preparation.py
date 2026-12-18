"""Prepare method-private training inputs from a verified shared trajectory view."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from vbl.models import LAST_HIDDEN, hidden_spec

from ..manifest import ROOT, digest, fingerprint, read, write
from ..protocol import EDITION, partition, publication, training_identity
from ..resources import artifact, component, protect_output, trajectory_path
from ..storage import writer
from ..trajectories.config import collection_config, positive
from ..trajectories.identity import describe
from ..trajectories.reader import TrajectoryReader


def check_params(method, cfg, params):
    if not all(
        callable(getattr(method, k, None)) for k in ("preparation_spec", "prepare", "fit_prepared")
    ):
        raise ValueError("method needs preparation_spec, prepare and fit_prepared")
    component(cfg["trajectory_version"])
    component(cfg["version"])
    data = params.get("data", {})
    if (
        set(data) != {"draws_per_question", "hard_cap"}
        or not all(map(positive, data.values()))
        or not positive(params["interval"])
        or data["hard_cap"] % params["interval"]
        or set(params)
        & {"samples_per_question", "seed", "train_count", "validation_count", "hard_cap"}
    ):
        raise ValueError("invalid trajectory selection or prediction grid")
    method.preparation_spec(cfg, params)


def private_path(paths, kind, meta, version):
    path = artifact(paths, kind, meta["dataset_id"], meta["model_id"], meta["method_id"], version)
    return protect_output(path, paths)


@dataclass
class Preparation:
    paths: dict
    meta: dict
    model_dir: Path
    batch_size: int

    cfg: Any = None
    adapter: Any = None
    replay: bool = False

    @cached_property
    def answers(self):
        from .answers import OfflineAnswers

        return OfflineAnswers(self.cfg, self.adapter, self.meta, self.replay)

    def batches(self, name, key, rows, compute):
        from .derivations import cached_batches

        return cached_batches(self, name, key, rows, compute)

    def location(self, kind, name, key):
        meta = self.meta
        identity = dict(
            owner=meta["method_id"],
            kind=kind,
            name=name,
            source_sha256=meta["source_sha256"],
            inputs_sha256=fingerprint(key),
        )
        cache_id = fingerprint(identity)
        folder = private_path(self.paths, kind, meta, meta["source_version"]) / cache_id
        protect_output(folder, self.paths)
        if meta["smoke"] and folder.resolve().is_relative_to(ROOT):
            raise ValueError("use --artifact-root outside the project for trial caches")
        if folder.is_symlink() or any(f.is_symlink() for f in folder.rglob("*")):
            raise ValueError("invalid private cache path")
        return folder, identity

    @contextmanager
    def prefix_cache(self, key):
        """Publish the split-specific, memory-mapped states as a single cache."""
        folder, identity = self.location("features", "prefixes", key)
        hit = folder.exists()
        if hit:
            manifest = read(folder / "manifest.json")
            if manifest != dict(**identity, checksums=manifest["checksums"]):
                raise ValueError("changed private prefix manifest")
            yield folder, True
            if self.meta["cache_sha256"] != manifest["checksums"]:
                raise ValueError("changed prefix states")
        else:
            with writer(folder), TemporaryDirectory(dir=folder.parent) as tmp:
                work = Path(tmp)
                yield work, False
                manifest = dict(**identity, checksums=self.meta["cache_sha256"])
                write(work / "manifest.json", manifest)
                work.rename(folder)
        self.meta["caches"]["features"] = dict(
            id=folder.name, hit=hit, sha256=fingerprint(manifest)
        )
        print("features", "reused" if hit else "created", folder, flush=True)

    def tensor(self, kind, name, key, compute):
        """Cache one tensor under its owner, raw version and effective dependencies."""
        import torch
        from safetensors.torch import load_file, save_file

        meta = self.meta
        folder, identity = self.location(kind, name, key)
        cache_id = folder.name
        file = component(name) + ".safetensors"
        hit = folder.exists()
        if not hit:
            with writer(folder), TemporaryDirectory(dir=folder.parent) as tmp:
                work = Path(tmp)
                value = compute().contiguous()
                if not torch.isfinite(value).all():
                    raise ValueError("nonfinite prepared tensor")
                save_file({name: value}, work / file)
                write(work / "manifest.json", dict(**identity, sha256=digest(work / file)))
                work.rename(folder)
        manifest = read(folder / "manifest.json")
        checksum = digest(folder / file)
        if manifest != dict(**identity, sha256=checksum):
            raise ValueError(f"changed {kind} cache: {folder}")
        tensor = load_file(folder / file)[name]
        meta["caches"][kind] = dict(id=cache_id, sha256=checksum, file=file, hit=hit)
        print(kind, "reused" if hit else "created", folder, flush=True)
        return tensor, folder / file


def resolve_source(args, cfg, params, paths):
    name = component(args.source_version or cfg["trajectory_version"])
    source = trajectory_path(paths, cfg["dataset_id"], cfg["model_id"], name)
    if args.smoke and not args.auto_collect:
        raise ValueError("--smoke on train requires --auto-collect")
    if args.auto_collect:
        from ..trajectories.collector import collect

        plan = collection_config(args.auto_collect, paths, smoke=args.smoke)
        spec = plan["collection"]
        if (
            plan["version"] != name
            or any(plan[k] != cfg[k] for k in ("dataset_id", "model_id"))
            or plan["workflow"]["reasoning_sampling"] != cfg["workflow"]["reasoning_sampling"]
            or any(
                plan["task"].get(k) != cfg["task"].get(k)
                for k in ("template", "system_prompt", "policy")
            )
            or spec["hard_cap"] < params["data"]["hard_cap"]
            or spec["samples_per_question"] < params["data"]["draws_per_question"]
        ):
            raise ValueError("auto-collection config does not match requested training source")
        if not source.exists():
            collect(plan, paths, check=args.check)
            if args.check:
                return None
    if not source.exists():
        raise FileNotFoundError(
            f"missing raw version {source}; use scripts/collect.py "
            "with the model's collect.json or --auto-collect COLLECT_CONFIG"
        )
    reader = TrajectoryReader(source)
    if args.auto_collect and (
        any(reader.protocol[k] != spec[k] for k in ("splits", "hard_cap", "seed"))
        or reader.meta["samples_per_question"] != spec["samples_per_question"]
        or reader.meta["acquisition"]["engine"] != spec["engine"]
        or reader.meta["save_text"] != spec["save_text"]
        or (reader.meta["parent"] or {}).get("version") != spec.get("parent_version")
        or reader.protocol["smoke"] != plan["smoke"]
    ):
        raise ValueError("existing raw version conflicts with auto-collection plan")
    if args.smoke and (
        not reader.protocol["smoke"]
        or list(reader.protocol["splits"][s] for s in ("train", "validation")) != args.smoke
    ):
        raise ValueError("unexpected smoke source")
    return reader


def train_shared(args, cfg, params, method, paths):
    started = perf_counter()
    reader = resolve_source(args, cfg, params, paths)
    if reader is None:
        return
    protocol = reader.protocol
    smoke = protocol["smoke"]
    cap = params["data"]["hard_cap"]
    draws = params["data"]["draws_per_question"]
    reader.require(draws, cap)
    raw = dict(protocol, save_text=reader.meta["save_text"])
    expected, prompts, index, adapter = describe(cfg, raw, smoke)
    if expected != protocol:
        raise ValueError("raw model, prompt, question or sampling protocol mismatch")
    split = partition(index)
    meta = dict(
        edition=EDITION,
        method_id=cfg["policy"],
        train_run_id=reader.folder.name,
        source_version=reader.folder.name,
        source_sha256=reader.sha,
        source_schema=reader.meta["schema"],
        source_engine=reader.meta["acquisition"]["engine"],
        acquisition=reader.meta["acquisition"],
        preparation_batch_size=cfg["batch_size"],
        answer_requests=0,
        answer_tokens=0,
        forward_sequences=0,
        source_draws=reader.meta["samples_per_question"],
        source_hard_cap=protocol["hard_cap"],
        source_prompt_sha256=protocol["prompt_sha256"],
        model_sha256=protocol["model_sha256"],
        model_id=cfg["model_id"],
        dataset_id=cfg["dataset_id"],
        dataset_version=protocol["dataset_version"],
        seed=protocol["seed"],
        interval=params["interval"],
        hard_cap=cap,
        samples_per_question=draws,
        partition=split,
        smoke=smoke,
        caches={},
        **training_identity(index, split),
        **method.preparation_spec(cfg, params),
    )
    if "answer_cap" in meta:
        from ..limits import check_context

        longest = max(p["length"] for part in prompts.values() for p in part.values())
        check_context(cfg, adapter, longest, cap)
    if params.get("feature") == LAST_HIDDEN:
        meta["feature_spec"] = hidden_spec(adapter.config).identity()
    version = component(args.version or cfg["version"])
    target = private_path(paths, "predictors", meta, version)
    if (
        smoke
        and not args.check
        and any(
            private_path(paths, k, meta, v).resolve().is_relative_to(ROOT)
            for k, v in (
                ("features", reader.folder.name),
                ("derived", reader.folder.name),
                ("predictors", version),
            )
        )
    ):
        raise ValueError("use --artifact-root outside the project for trial training")
    print(
        "source",
        reader.folder,
        "available",
        reader.meta["samples_per_question"],
        "cap",
        protocol["hard_cap"],
        "selected",
        draws,
        "cap",
        cap,
        "predictor",
        target,
        flush=True,
    )
    if args.check:
        reader.verify(prompts)
        print("verified", protocol["splits"], "smoke", smoke)
        return
    if target.exists() and not args.prepare_only:
        raise FileExistsError(f"choose an unused predictor version: {target}")

    def view():
        held_out = set(split["replay"])
        for group in ("train", "validation"):
            for row in reader.rows(
                group, draws, cap, prompts=prompts[group], decode=adapter.decode
            ):
                if row["sample_id"] not in held_out:
                    yield row

    context = Preparation(paths, meta, Path(cfg["model"]["path"]), cfg["batch_size"], cfg, adapter)
    prepared = method.prepare(view(), context, params)
    meta["preparation_seconds"] = perf_counter() - started
    print(
        "preparation",
        {
            k: meta[k]
            for k in (
                "feature_sequences",
                "forward_sequences",
                "answer_requests",
                "answer_tokens",
                "preparation_seconds",
            )
            if k in meta
        },
        flush=True,
    )
    if args.prepare_only:
        return
    started = perf_counter()
    with writer(target), TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        meta["predictor_version"] = version
        model, report = method.fit_prepared(work, prepared, meta, params)
        meta["fit_seconds"] = perf_counter() - started
        if "feature_spec" in meta and (
            model.get("width") != meta["feature_spec"]["width"]
            or model.get("feature") != meta["feature_spec"]["name"]
        ):
            raise ValueError("trained predictor does not match decoder feature specification")
        write(work / "selection.json", report)
        write(work / "training_config.json", params)
        write(work / "predictor.json", dict(metadata=meta, model=model))
        write(work / "publication.json", publication(work))
        work.rename(target)
    print("published", target)
