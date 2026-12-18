from vbl_evaluation import NumericScorer
from vbl_policies.registry import METHODS
from vbl_workflows import AnswerBudget, Sampling

from .manifest import ROOT, read
from .resources import child, component, roots


def component_config(group, name):
    return read(ROOT / "configs" / group / (component(name) + ".json"))


def resolve(path, paths=None, split="test"):
    paths = paths or roots()
    raw = read(path)
    base = raw.pop("base", None)
    cfg = {**(read(path.parent / base) if base else {}), **raw}
    fields = set(
        "schema_version setting_id dataset model backend task evaluation workflow batch_size "
        "reasoning_budgets_per_query seeds record_level methods policy version training".split()
    )
    if split == "collection":
        fields.difference_update({"training", "methods", "policy"})
        fields.add("collection")
    elif split == "training":
        fields.add("trajectory_version")
    if split == "collection" and "collection" not in cfg:
        raise ValueError("use the experiment-level collect.json without a policy")
    if split == "training" and not {"trajectory_version", "training", "version"} <= cfg.keys():
        raise ValueError("use train.json with trajectory_version from the shared collect.json")
    if cfg.keys() - fields or cfg.get("schema_version") != 2:
        raise ValueError(f"unknown configuration fields or version: {cfg.keys() - fields}")
    if split != "collection" and cfg["record_level"] not in ("basic", "decision", "trace"):
        raise ValueError("invalid record level")
    for key in (
        ("task", "workflow") if split == "collection" else ("task", "evaluation", "workflow")
    ):
        cfg[key] = component_config(key + "s" if key != "evaluation" else key, cfg[key])
    sampling = cfg["workflow"]["reasoning_sampling"]
    if isinstance(sampling, str):
        cfg["workflow"]["reasoning_sampling"] = component_config("sampling", sampling)
    for key in ("dataset", "model"):
        cfg[key + "_id"] = component(cfg[key])
    ds = component_config("datasets", cfg["dataset"])
    meta = read(child(ROOT / "configs/datasets", ds["manifest"]))
    if meta["version"] != ds["version"]:
        raise ValueError("dataset version mismatch")

    cfg["training_identity"] = meta.get("training_identity")

    def spec(name):
        if name not in meta["splits"]:
            raise ValueError(f"missing dataset split: {name}")
        row = meta["splits"][name]
        return dict(
            format=ds["format"],
            dataset_id=ds["dataset_id"]
            if name == "test"
            else ds.get("training_id", ds["dataset_id"]),
            version=ds["version"],
            split=name,
            fields=ds.get("fields", {}),
            samples=row["samples"],
            **{k: row[k] for k in ("source_samples", "offset") if k in row},
            sha256=row["sha256"],
            path=str(child(child(paths["data_root"], ds["root"]), row["file"])),
        )

    if split in ("training", "collection"):
        cfg["splits"] = {k: spec(k) for k in ("train", "validation")}
        if split == "training" and (cfg.get("policy") not in METHODS or "methods" in cfg):
            raise ValueError("need a training config")
    else:
        cfg["dataset"] = spec(split)
        names = []
        for entry in cfg.get("methods", []):
            name = entry["policy"]
            if (
                name not in METHODS
                or name in names
                or entry.keys() - {"policy", "predictor_version", "options"}
            ):
                raise ValueError(f"unknown or duplicate policy: {name}")
            names.append(name)
        if cfg.keys() & {"training", "policy", "version"}:
            raise ValueError("mixed run and training configuration")
        if not names:
            raise ValueError("empty method matrix")
    backend = cfg.pop("backend")
    model = {
        **component_config("models", cfg["model"]),
        **component_config("backends", backend),
        "backend": backend,
    }
    model["path"] = str(child(paths["model_root"], model["path"]))
    if backend not in {"fake", "vllm"} or model["dtype"] != "bfloat16":
        raise ValueError("unsupported experiment backend or dtype")
    cfg["model"] = model
    if (
        type(cfg["batch_size"]) is not int
        or not 0 < cfg["batch_size"] <= model["resident_capacity"]
    ):
        raise ValueError("batch exceeds resident capacity")
    flow = cfg["workflow"]
    if split == "collection":
        from .trajectories.config import validate

        validate(cfg)
        return cfg
    for key, minimum in (("seeds", 0), ("reasoning_budgets_per_query", 1)):
        values = cfg[key]
        if (
            not values
            or len(set(values)) != len(values)
            or any(type(x) is not int or x < minimum for x in values)
        ):
            raise ValueError(f"invalid {key}")
    if max(cfg["reasoning_budgets_per_query"]) > flow["reasoning_hard_cap"]:
        raise ValueError("allocation exceeds hard cap")
    for seed in cfg["seeds"]:
        Sampling(seed=seed, **flow["reasoning_sampling"])
    Sampling(**flow["answer_sampling"])
    AnswerBudget(**flow["answer_budget"])
    NumericScorer(**cfg["evaluation"])
    return cfg


def generation_protocol(cfg):
    from .manifest import fingerprint

    return fingerprint({k: cfg[k] for k in ("task", "workflow", "evaluation", "model_id")})
