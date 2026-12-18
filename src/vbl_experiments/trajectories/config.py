"""Resolve public generation settings separately from policy training."""

from vbl_workflows import Sampling

from ..config import resolve
from ..resources import component

SPLITS = ("train", "validation")


def positive(value):
    return type(value) is int and value > 0


def validate(cfg):
    component(cfg.get("version"))
    spec = cfg.get("collection", {})
    required = {"splits", "seed", "engine", "samples_per_question", "hard_cap", "save_text"}
    if not isinstance(spec, dict) or set(spec) - {"parent_version"} != required:
        raise ValueError("missing or unknown collection fields")
    if "parent_version" in spec and component(spec["parent_version"]) == cfg["version"]:
        raise ValueError("cyclic parent version")
    if spec["engine"] not in ("vbl", "native") or cfg["model"]["backend"] != "vllm":
        raise ValueError("collection requires vllm and a vbl or native engine")
    if type(spec["seed"]) is not int or spec["seed"] < 0 or type(spec["save_text"]) is not bool:
        raise ValueError("invalid root seed or save_text")
    if not positive(spec["hard_cap"]) or not positive(spec["samples_per_question"]):
        raise ValueError("invalid collection cap or draws")
    expected = {key: cfg["splits"][key]["samples"] for key in SPLITS}
    if spec["splits"] != expected or not all(map(positive, spec["splits"].values())):
        raise ValueError(
            "collection needs the frozen train/validation counts; use --smoke for trials"
        )
    options = cfg["workflow"]["reasoning_sampling"]
    if set(options) != {"temperature", "top_p", "ignore_eos"} or options["ignore_eos"] is not False:
        raise ValueError("raw trajectories require natural EOS and explicit sampling options")
    Sampling(**options)


def collection_config(path, paths, *, engine=None, version=None, smoke=None):
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; use the experiment-level collect.json")
    cfg = resolve(path, paths, "collection")
    spec = cfg["collection"]
    if engine is not None:
        spec["engine"] = engine
    if version is not None:
        cfg["version"] = version
    validate(cfg)
    if smoke is not None:
        counts = dict(zip(SPLITS, smoke, strict=True))
        if (
            any(not positive(n) or n > spec["splits"][s] for s, n in counts.items())
            or counts["validation"] < 2
        ):
            raise ValueError("invalid smoke size, need at least two validation questions")
        spec["splits"] = counts
    cfg["smoke"] = smoke is not None
    return cfg
