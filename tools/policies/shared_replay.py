"""Rebuild only held-out inputs after validating the publication and raw source."""

from importlib import import_module
from pathlib import Path

from vbl.models import hidden_spec
from vbl_experiments.config import resolve
from vbl_experiments.manifest import ROOT, read
from vbl_experiments.protocol import partition, publication, require_source, training_identity
from vbl_experiments.resources import artifact, component, roots, trajectory_path
from vbl_experiments.training.preparation import Preparation
from vbl_experiments.trajectories.identity import describe
from vbl_experiments.trajectories.reader import TrajectoryReader
from vbl_policies.common.training_rows import token_rows


def verified_source(folder, source, name, model=None, config=None):
    """Resolve and verify the exact raw version cited by the published predictor."""
    meta = read(folder / "predictor.json")["metadata"]
    version = require_source(meta)
    if meta["method_id"] != name or publication(folder) != read(folder / "publication.json"):
        raise ValueError("wrong method or changed replay publication")
    ds, mid = component(meta["dataset_id"]), component(meta["model_id"])
    if len(folder.resolve().parents) < 5:
        raise ValueError("need standard predictor directory for private replay caches")
    paths = roots({"artifact_root": folder.resolve().parents[4]})
    if (
        artifact(paths, "predictors", ds, mid, name, meta["predictor_version"]).resolve()
        != folder.resolve()
    ):
        raise ValueError("need standard predictor directory for private replay caches")
    cfg = resolve(
        config or ROOT / "experiments" / ds / mid / "train" / f"{name}.json", paths, "training"
    )
    if cfg["policy"] != name:
        raise ValueError("wrong replay training config")
    if model is not None:
        cfg["model"]["path"] = str(model)
    method = import_module("vbl_policies." + name + ".training")
    if method.protocol(cfg) != meta["forecast_protocol"]:
        raise ValueError("changed replay task or scoring protocol")
    source = source or trajectory_path(paths, ds, mid, version)
    if source.name != version:
        raise ValueError("wrong trajectory version for this predictor")
    reader = TrajectoryReader(source, meta["source_sha256"])
    if reader.protocol["model_sha256"] != meta["model_sha256"]:
        raise ValueError("wrong replay model identity")
    raw = dict(reader.protocol, save_text=reader.meta["save_text"])
    expected, prompts, index, adapter = describe(cfg, raw, meta["smoke"])
    split = partition(index)
    if meta.get("feature_spec") != hidden_spec(adapter.config).identity():
        raise ValueError("predictor feature specification differs from replay model")
    if (
        expected != reader.protocol
        or split != meta["partition"]
        or any(meta[k] != v for k, v in training_identity(index, split).items())
    ):
        raise ValueError("changed replay dataset, model or partition")
    state = dict(meta, caches={}, answer_requests=0, answer_tokens=0, forward_sequences=0)
    context = Preparation(
        paths, state, Path(cfg["model"]["path"]), cfg["batch_size"], cfg, adapter, replay=True
    )
    return context, reader, prompts


def held_out(folder, source, name, model=None, config=None):
    from vbl_policies.common.prefix_states import private_prefixes

    context, reader, prompts = verified_source(folder, source, name, model, config)
    meta = context.meta
    held = set(meta["partition"]["replay"])
    view = reader.rows(
        "validation", meta["samples_per_question"], meta["hard_cap"], prompts=prompts["validation"]
    )
    rows = list(token_rows(r for r in view if r["sample_id"] in held))
    if not rows or len(rows) != len(held):
        raise ValueError("missing replay questions")
    if name == "live_correct":
        from vbl_policies.live_correct import training as method

        method.label_rows(rows, context)
    else:
        from vbl_policies.common.answer_data import label_endpoints

        label_endpoints(rows, context)
    if name == "greedy_gain":
        from vbl_policies.common.hidden import PromptEncoder
        from vbl_policies.common.initial_data import initial_states
        from vbl_policies.greedy_gain.protocol import FEATURE

        features, _ = initial_states(rows, context, PromptEncoder, FEATURE)
    else:
        features = private_prefixes({"replay": rows}, context)["replay"]
    return rows, features
