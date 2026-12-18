"""Machine-local paths are never part of model or sampling identity."""

import os
import re
from pathlib import Path

from .manifest import ROOT, read

DEFAULTS = dict(
    data_root="data",
    model_root="models",
    artifact_root="artifacts",
    result_root="results",
    log_root="logs",
    cache_root=".cache",
)


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"invalid resource ID {value!r}")
    return value


def child(root, tail):
    p = Path(tail)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"invalid component path: {p}")
    return root / p


def roots(overrides=None, project=ROOT):
    local = project / "configs/paths.local.json"
    cfg = read(local) if local.exists() else {}
    if cfg.keys() - DEFAULTS.keys():
        raise ValueError("unknown resource root")
    result = {}
    for k, default in DEFAULTS.items():
        raw = (overrides or {}).get(k) or os.environ.get("VBL_" + k.upper()) or cfg.get(k, default)
        result[k] = project / Path(raw).expanduser()
    return result


def existing(path):
    try:
        target = path.resolve(strict=True)
        if not os.access(target, os.R_OK):
            raise PermissionError(target)
        return target
    except (RuntimeError, OSError) as exc:
        raise ValueError(f"missing, cyclic or unreadable resource {path}: {exc}") from exc


def protect_output(path, paths):
    target = path.resolve()
    for k in ("model_root", "data_root"):
        root = paths[k]
        inputs = [root]
        if root.is_dir():
            inputs.extend(p for p in root.rglob("*") if p.is_symlink())
        for p in inputs:
            try:
                resolved = p.resolve()
            except (RuntimeError, OSError):
                # An unrelated optional resource can be offline.
                continue
            if target.is_relative_to(resolved):
                raise ValueError(f"output overlaps a read-only resource: {path} -> {p}")
    return path


def add_paths(parser):
    for key in DEFAULTS:
        parser.add_argument("--" + key.replace("_", "-"), type=Path)


def trajectory_path(paths, dataset, model, version):
    return (
        paths["artifact_root"]
        / "trajectories"
        / component(dataset)
        / component(model)
        / component(version)
    )


def artifact(paths, kind, dataset, model, method, version):
    return (
        paths["artifact_root"]
        / component(kind)
        / component(dataset)
        / component(model)
        / component(method)
        / component(version)
    )
