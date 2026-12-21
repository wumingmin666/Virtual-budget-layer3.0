from vbl.models import validate_chat_template_kwargs
from vbl_evaluation import build_scorer
from vbl_policies.registry import METHODS
from vbl_workflows import AnswerBudget, OutputProtocol, Sampling

from .manifest import ROOT, read
from .resources import child, component, roots


def component_config(group, name):
    return read(ROOT / "configs" / group / (component(name) + ".json"))


def _override(cfg, section, key):
    values = cfg.pop(section, {})
    if not isinstance(values, dict) or values.keys() - {key}:
        raise ValueError(f"unsupported {section} override")
    if key in values and (type(values[key]) is not int or values[key] <= 0):
        raise ValueError(f"invalid {section}.{key}")
    return values.get(key)


def _runtime(cfg, resources, backend):
    if cfg["schema_version"] == 3:
        if resources.keys() - {
            "path",
            "dtype",
            "output_protocol",
            "max_model_len",
            "chat_template_kwargs",
        }:
            raise ValueError("unsupported model field")
        if "chat_template_kwargs" in resources:
            validate_chat_template_kwargs(resources["chat_template_kwargs"])
        if backend.keys() - {
            "engine",
            "resident_capacity",
            "gpu_memory_utilization",
            "max_model_len",
        }:
            raise ValueError("unsupported backend field")
        for component in (resources, backend):
            if "max_model_len" in component:
                length = component["max_model_len"]
                if type(length) is not int or length <= 0:
                    raise ValueError("invalid component max_model_len")
    override = _override(cfg, "runtime", "max_model_len")
    limits = {
        "runtime": override,
        "model": resources.get("max_model_len"),
        "backend": backend.get("max_model_len"),
    }
    if cfg["schema_version"] == 2:
        limits = {"backend": limits["backend"], "model": limits["model"]}
    source = next((k for k, v in limits.items() if v is not None), "metadata")
    context = limits.get(source)
    cap = _override(cfg, "workflow_overrides", "reasoning_hard_cap")
    if cap is not None:
        cfg["workflow"]["reasoning_hard_cap"] = cap
    cfg["limit_sources"] = dict(
        max_model_len=source, reasoning_hard_cap="workflow_overrides" if cap else "workflow"
    )
    hard = cfg["workflow"]["reasoning_hard_cap"]
    if (
        type(hard) is not int
        or hard <= 0
        or (context is not None and (type(context) is not int or context <= 0))
    ):
        raise ValueError("invalid reasoning_hard_cap or max_model_len")
    return {**resources, **backend, "max_model_len": context}


def resolve(path, paths=None, split="test", *, budgets=None, inspection=False):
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
        raise ValueError("training requires trajectory_version from the shared collect.json")
    if cfg.get("schema_version") == 3:
        fields.update({"runtime", "workflow_overrides"})
    if cfg.keys() - fields or cfg.get("schema_version") not in (2, 3):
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
    backend_cfg = component_config("backends", backend)
    engine = backend_cfg.pop("engine", backend)
    if not isinstance(engine, str):
        raise ValueError("unsupported experiment backend or dtype")
    model = _runtime(cfg, component_config("models", cfg["model"]), backend_cfg)
    model["backend"] = engine
    if backend != engine:
        model["backend_profile"] = backend
    model["path"] = str(child(paths["model_root"], model["path"]))
    if engine not in {"fake", "vllm"} or model["dtype"] != "bfloat16":
        raise ValueError("unsupported experiment backend or dtype")
    model.setdefault("output_protocol", {"mode": "plain"})
    OutputProtocol.from_config(model)
    if "chat_template_kwargs" in model:
        model["chat_template_kwargs"] = dict(
            validate_chat_template_kwargs(model["chat_template_kwargs"])
        )
    cfg["model"] = model
    if (
        type(cfg["batch_size"]) is not int
        or not 0 < cfg["batch_size"] <= model["resident_capacity"]
    ):
        raise ValueError("batch exceeds resident capacity")
    flow = cfg["workflow"]
    if split in ("training", "collection") or inspection:
        cfg.pop("reasoning_budgets_per_query", None)
        cfg.pop("seeds", None)
    if split == "collection":
        from .trajectories.config import validate

        validate(cfg)
        return cfg
    if split == "training" or inspection:
        Sampling(**flow["reasoning_sampling"])
        Sampling(**flow["answer_sampling"])
        AnswerBudget(**flow["answer_budget"])
        build_scorer(cfg["evaluation"])
        return cfg
    if budgets is not None:
        cfg["reasoning_budgets_per_query"] = budgets
    for key, minimum in (("seeds", 0), ("reasoning_budgets_per_query", 1)):
        values = cfg.get(key)
        if (
            not isinstance(values, list)
            or not values
            or any(type(x) is not int or x < minimum for x in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"invalid {key}")
    if max(cfg["reasoning_budgets_per_query"]) > flow["reasoning_hard_cap"]:
        raise ValueError("allocation exceeds hard cap")
    for seed in cfg["seeds"]:
        Sampling(seed=seed, **flow["reasoning_sampling"])
    Sampling(**flow["answer_sampling"])
    AnswerBudget(**flow["answer_budget"])
    build_scorer(cfg["evaluation"])
    return cfg


def generation_protocol(cfg):
    from .manifest import fingerprint

    fields = dict(
        output_protocol=cfg["model"].get("output_protocol"),
        **{k: cfg[k] for k in ("task", "workflow", "evaluation", "model_id")},
    )
    if cfg["model"].get("chat_template_kwargs"):
        fields["chat_template_kwargs"] = cfg["model"]["chat_template_kwargs"]
    return fingerprint(fields)
