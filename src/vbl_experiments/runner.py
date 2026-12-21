"""Run the same question matrix with independent policy factories."""

from __future__ import annotations

import argparse
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from vbl import VBLRuntime
from vbl_policies.registry import LEARNED, build_factory, prepare_options
from vbl_workflows import ScriptedModelAdapter

from .config import component_config, generation_protocol, resolve
from .dataset import load_data
from .execution import make_task, run_cell
from .manifest import (
    ROOT,
    comparison_identity,
    digest,
    fingerprint,
    identity,
    model_files,
    read,
    write,
)
from .protocol import EDITION, batch_identity, validate_predictor
from .resources import add_paths, artifact, component, protect_output, roots
from .validation import validate_cell


def feature_source(need, backend, width):
    """Record static requirements separately from the worker's runtime confirmation."""
    from vbl.errors import CapabilityError

    if backend != "vllm":
        raise CapabilityError(f"{backend} does not provide model features in experiments")
    from vbl.backends.vllm import observation_candidate

    candidate = observation_candidate(width)
    if candidate is None:
        raise CapabilityError("need decoder width and patched vLLM with VLLM_USE_V2_MODEL_RUNNER=0")
    if need.width is None or not need.matches(candidate):
        raise CapabilityError(f"incompatible predictor requirements {need} for decoder {candidate}")
    return dict(
        provider="vllm_v1",
        boundary=need.boundaries[-1],
        boundaries=list(need.boundaries),
        feature=need.name,
        width=width,
        dtype=need.dtype,
        sample_recovery=need.sample_recovery,
    )


def factories_for(cfg, paths, model_sha):
    decoder = None
    factories = {}
    info = {}
    training_set = None
    for entry in cfg["methods"]:
        name = entry["policy"]
        options = component_config("policies", name)
        overrides = entry.get("options", {})
        if not isinstance(overrides, dict) or overrides.keys() & {
            "method_id",
            "encoder",
            "model_sha256",
            "checkpoint",
        }:
            raise ValueError("reserved policy option")
        if options.pop("method_id") != name:
            raise ValueError("policy ID mismatch")
        options.update(overrides)
        if name == "fixed" and cfg["dataset"]["split"] == "test" and "allocations" in options:
            raise ValueError("formal Fixed requires equal allocation")
        item = {"options": {"method_id": name, **options}}
        checkpoint = None
        extra = {}
        version_id = entry.get("predictor_version")
        if name in LEARNED:
            if not version_id:
                raise ValueError(f"predictor_version required: {name}")
            folder = artifact(
                paths, "predictors", cfg["dataset_id"], cfg["model_id"], name, version_id
            )
            checkpoint = folder / "predictor.json"
            meta = read(checkpoint)["metadata"]
            if meta["method_id"] != name or meta["model_sha256"] != model_sha:
                raise ValueError(f"{name}: predictor owner or model mismatch")
            validate_predictor(cfg, meta, checkpoint, version_id)
            split_identity = (meta["dataset_sha256"], meta["validation_sha256"])
            if training_set and training_set != split_identity:
                raise ValueError("training question sets differ")
            training_set = split_identity
            extra = prepare_options(
                name,
                cfg,
                meta,
                Path(cfg["model"]["path"]),
                model_sha,
                options,
                generation_protocol(cfg),
            )
            item.update(
                checkpoint=digest(checkpoint),
                publication=digest(folder / "publication.json"),
                training=meta,
            )
        elif version_id is not None:
            raise ValueError("unexpected predictor")
        factories[name] = build_factory(name, checkpoint=checkpoint, **extra, **options)
        need = getattr(factories[name], "feature_requirement", None)
        if need is not None:
            from vbl.models import ModelAdapter

            model = cfg["model"]
            if decoder is None:
                decoder = ModelAdapter(
                    model["path"],
                    model["max_model_len"],
                    chat_template_kwargs=model.get("chat_template_kwargs"),
                ).metadata
            item["feature_source"] = feature_source(need, model["backend"], decoder.hidden_size)
        info[name] = item
    return factories, info


def engine(cfg, refs):
    model = cfg["model"]
    if model["backend"] == "fake":
        from vbl.backends import FakeBackend

        scripts = {ref.key.sample_id: "?" * (20 + 17 * (i % 15)) for i, ref in enumerate(refs)}
        return FakeBackend(), ScriptedModelAdapter(scripts, dict.fromkeys(scripts, "1"))
    from vbl.backends.vllm import VLLMBackend

    backend = VLLMBackend(
        model["path"],
        resident_capacity=model["resident_capacity"],
        max_model_len=model["max_model_len"],
        gpu_memory_utilization=model["gpu_memory_utilization"],
        chat_template_kwargs=model.get("chat_template_kwargs"),
    )
    return backend, backend.model_adapter


def execute(cfg, batches, refs, factories, manifest, out, runtime, adapter):
    start = time.perf_counter()
    task = make_task(cfg)
    cells = 0
    for method, factory in factories.items():
        folder = out / "runs" / method
        for rate in cfg["reasoning_budgets_per_query"]:
            for seed in cfg["seeds"]:
                path = folder / f"budget-{rate}" / f"seed-{seed}"
                if not (path / "completed.json").exists():
                    if (out / "completed.json").exists():
                        raise ValueError(f"missing completed cell: {path}")
                    if path.exists():
                        pending = out / "incomplete" / method / path.parent.name
                        pending.mkdir(parents=True, exist_ok=True)
                        path.rename(pending / f"{path.name}-{time.time_ns()}")
                    run_cell(
                        runtime,
                        adapter,
                        task,
                        batches,
                        refs,
                        {**manifest, "policy": method},
                        folder,
                        rate,
                        seed,
                        factory,
                    )
                validate_cell(path, manifest, method, rate, seed)
                cells += 1
    if digest(Path(cfg["dataset"]["path"])) != cfg["dataset"]["sha256"]:
        raise ValueError("dataset changed during generation")
    marker = out / "completed.json"
    if marker.exists():
        summary = read(marker)
        if (
            summary.get("experiment_id") != manifest["experiment_id"]
            or summary["setting_sha256"] != manifest["setting_sha256"]
            or summary["cells"] != cells
        ):
            raise ValueError("invalid completion metadata")
    else:
        write(
            out / "completed.json",
            dict(
                setting_sha256=manifest["setting_sha256"],
                experiment_id=manifest["experiment_id"],
                cells=cells,
                wall_seconds=time.perf_counter() - start,
            ),
        )


def preview(cfg, paths):
    spec = cfg["dataset"]
    n = cfg.get("limit", spec["samples"])
    if not 0 < n <= spec["samples"]:
        raise ValueError("unexpected sample count")
    cells = len(cfg["methods"]) * len(cfg["seeds"]) * len(cfg["reasoning_budgets_per_query"])
    print(spec["split"], n, "samples", cells, "cells", n * cells, "records")
    for item in cfg["methods"]:
        name = item["policy"]
        if name in LEARNED:
            folder = artifact(
                paths,
                "predictors",
                cfg["dataset_id"],
                cfg["model_id"],
                name,
                item["predictor_version"],
            )
            print(name, folder, "present" if (folder / "publication.json").is_file() else "missing")
        else:
            print(name, "no predictor")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--methods", nargs="+", help="subset of configured policy IDs in matrix order")
    p.add_argument("--budgets", nargs="+", type=int, help="reasoning tokens per query")
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--formal", action="store_true", help="explicitly use the complete test partition"
    )
    p.add_argument(
        "--preview", action="store_true", help="expand matrix without loading data or weights"
    )
    p.add_argument("--limit", type=int, help="development only: first N questions and first seed")
    p.add_argument("--record-level", choices=["basic", "decision", "trace"])
    add_paths(p)
    args = p.parse_args()
    paths = roots(vars(args))
    if args.formal and args.limit is not None:
        p.error("--limit is restricted to development")
    cfg = resolve(
        args.config, paths, "test" if args.formal else "development", budgets=args.budgets
    )
    if args.methods is not None:
        selected = set(args.methods)
        if len(selected) != len(args.methods):
            p.error("duplicate method in --methods")
        unknown = selected.difference(entry["policy"] for entry in cfg["methods"])
        if unknown:
            p.error(f"methods not in configured matrix: {sorted(unknown)}")
        cfg["methods"] = [entry for entry in cfg["methods"] if entry["policy"] in selected]
    print(
        "effective limits",
        cfg["limit_sources"],
        cfg["model"]["max_model_len"],
        cfg["workflow"]["reasoning_hard_cap"],
    )
    cfg["edition"] = EDITION
    if args.formal and cfg["model"]["backend"] == "fake":
        p.error("Fake is restricted to development")
    if args.limit is not None:
        cfg.update(limit=args.limit, seeds=cfg["seeds"][:1])
    if args.record_level:
        cfg["record_level"] = args.record_level
    if cfg["workflow"]["answer_budget"]["mode"] != "guaranteed" or not cfg["workflow"].get(
        "finalize_on_policy_finish"
    ):
        raise ValueError("comparisons require guaranteed finalization")
    model = cfg["model"]
    fake = model["backend"] == "fake"
    if fake:
        cfg["workflow"]["finalization_mode"] = "prompt_only"
    if args.preview:
        preview(cfg, paths)
        return
    batches, refs = load_data(cfg)
    if not fake:
        from .limits import check_run_context

        check_run_context(cfg, batches)
    files = {} if fake else model_files(Path(model["path"]))
    factories, info = factories_for(cfg, paths, fingerprint(files))
    deps = (
        {"fake": "builtin"}
        if fake
        else {k: version(k) for k in ["torch", "transformers", "vllm", "xgrammar"]}
    )
    manifest = dict(
        sample_order=batch_identity(batches),
        setting=cfg,
        setting_sha256=identity(cfg),
        methods=info,
        layout="runs",
        dependencies=deps,
        model_files=files,
        sources={str(q.relative_to(ROOT)): digest(q) for q in sorted((ROOT / "src").rglob("*.py"))},
    )
    if not fake and (ROOT / ".deps/source-manifest.json").exists():
        manifest["vllm_source"] = read(ROOT / ".deps/source-manifest.json")
    manifest["comparison_sha256"] = comparison_identity(manifest)
    cells = len(info) * len(cfg["reasoning_budgets_per_query"]) * len(cfg["seeds"])
    print(
        "dataset",
        cfg["dataset_id"],
        cfg["dataset"]["split"],
        "model",
        cfg["model_id"],
        "expected cells",
        cells,
    )
    for entry in cfg["methods"]:
        name = entry["policy"]
        if "training" in info[name]:
            meta = info[name]["training"]
            print(
                name,
                entry["predictor_version"],
                "source",
                meta.get("train_run_id"),
                "train",
                meta.get("train_count"),
                "validation",
                meta.get("validation_count"),
            )
    print(
        "samples",
        len(refs),
        "batches",
        len(batches),
        "methods",
        list(info),
        "budgets",
        cfg["reasoning_budgets_per_query"],
        "seeds",
        cfg["seeds"],
        "backend",
        model["backend"],
    )
    if args.check:
        return
    default = (
        paths["result_root"]
        / ("experiments" if args.formal else "development")
        / cfg["dataset_id"]
        / cfg["model_id"]
    )
    if not args.formal and not args.output and not args.result_root:
        default = Path(mkdtemp(prefix="vbl-dev-"))
    out = protect_output(
        args.output or default / (component(cfg["setting_id"]) + "-" + str(time.time_ns())), paths
    )
    print("output", out)
    if args.resume:
        if not args.output:
            raise ValueError("--resume needs an explicit --output")
        saved = read(out / "manifest.json")
        manifest["experiment_id"] = saved.get("experiment_id")
        if (
            not manifest["experiment_id"]
            or identity(saved["setting"]) != saved["setting_sha256"]
            or {k: v for k, v in saved.items() if k != "setting"}
            != {k: v for k, v in manifest.items() if k != "setting"}
        ):
            raise ValueError("resume requires identical run and source fingerprints")
    else:
        manifest["experiment_id"] = uuid4().hex
        out.mkdir(parents=True, exist_ok=False)
        write(out / "manifest.json", manifest)
    backend, adapter = engine(cfg, refs)
    with VBLRuntime(backend) as runtime:
        execute(cfg, batches, refs, factories, manifest, out, runtime, adapter)
