"""Release checks for built-in policies and the canonical GSM8K comparison."""

import ast
from importlib import import_module
from importlib.util import resolve_name

import pytest

from vbl_experiments.manifest import DEFAULT, ROOT, read
from vbl_policies import registry
from vbl_policies.registry import LEARNED, METHODS

POLICIES = ROOT / "src/vbl_policies"
MATRIX = DEFAULT.parent.parent


def test_incomplete_registration_cannot_silently_run_a_baseline(monkeypatch):
    monkeypatch.setattr(registry, "METHODS", (*METHODS, "unfinished"))
    with pytest.raises(ValueError, match="no factory"):
        registry.build_factory("unfinished")


def test_registered_methods_have_unique_owners_and_docs():
    assert len(set(METHODS)) == len(METHODS)
    configs = ROOT / "configs/policies"
    assert {path.stem for path in configs.glob("*.json")} == set(METHODS)
    for name in METHODS:
        assert read(configs / f"{name}.json")["method_id"] == name
        assert (ROOT / "docs/policies" / f"{name}.md").is_file()


@pytest.mark.parametrize("name", LEARNED)
def test_canonical_gsm8k_comparison(name):
    """No per-method substitutions for the shared workflow, data, seeds or controls."""
    folder = MATRIX / name
    base = read(MATRIX / "base.json")
    train = read(folder / "train.json")
    raw = read(MATRIX / "collect.json")
    assert "policy" not in raw and raw["collection"]["splits"] == {"train": 6000, "validation": 700}
    assert not (folder / "collect.json").exists()
    impl = import_module(f"vbl_policies.{name}.training")
    assert all(callable(getattr(impl, k)) for k in ("prepare", "preparation_spec", "fit_prepared"))
    assert not any(
        hasattr(impl, k) for k in ("collect", "collect_samples", "collection_spec", "fit_hidden")
    )
    assert train == {
        "base": "../base.json",
        "policy": name,
        "training": f"{name}/{base['model']}",
        "version": train["version"],
        "trajectory_version": raw["version"],
    }
    assert read(folder / "run.json") == {
        "base": "../base.json",
        "methods": [
            {"policy": name, "predictor_version": train["version"]},
            {"policy": "round_robin"},
            {"policy": "fixed"},
        ],
    }
    params = read(ROOT / "configs/predictors" / (train["training"] + ".json"))
    assert (params["method_id"], params["model"]) == (name, base["model"])
    assert 0 < params["data"]["draws_per_question"] <= raw["collection"]["samples_per_question"]
    assert 0 < params["data"]["hard_cap"] <= raw["collection"]["hard_cap"]
    assert not params.keys() & {
        "seed",
        "samples_per_question",
        "train_count",
        "validation_count",
        "hard_cap",
    }


def imported_modules(path):
    package = ".".join(path.parent.relative_to(ROOT / "src").parts)
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield module
            yield from (module + "." + item.name for item in node.names)


@pytest.mark.parametrize("name", METHODS)
def test_online_method_import_boundaries(name):
    """Detect direct imports, including function-local and relative imports."""
    forbidden = {
        "vbl_evaluation",
        "vbl_experiments",
        "vbl_datasets",
        "vbl_workflows",
        "vbl_tasks",
        "tools",
        "scripts",
        "transformers",
        "vllm",
    }
    for path in (POLICIES / name).rglob("*.py"):
        if "training" in path.relative_to(POLICIES / name).parts:
            continue
        for module in imported_modules(path):
            parts = module.split(".")
            assert parts[0] not in forbidden, (path, module)
            if parts[0] == "vbl_policies":
                assert "training" not in parts, (path, module)
                if len(parts) > 1 and parts[1] in METHODS:
                    assert parts[1] == name, (path, module)


def test_runtime_has_no_policy_or_experiment_dependency():
    for path in (ROOT / "src/vbl").rglob("*.py"):
        for module in imported_modules(path):
            assert not module.startswith("vbl_"), (path, module)
