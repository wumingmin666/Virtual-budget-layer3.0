import pytest

from vbl_experiments.config import _runtime, resolve
from vbl_experiments.manifest import ROOT, read, write

X = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct"


def test_limits():
    cfg = dict(schema_version=3, workflow=dict(reasoning_hard_cap=256))
    model = dict(max_model_len=4096)
    backend = dict(max_model_len=2048)
    assert _runtime(cfg, {}, backend)["max_model_len"] == 2048
    assert _runtime(cfg, model, backend)["max_model_len"] == 4096
    assert (
        _runtime(dict(cfg, runtime={"max_model_len": 8192}), model, backend)["max_model_len"]
        == 8192
    )
    with pytest.raises(ValueError, match="model field"):
        _runtime(cfg, dict(model, resident_capacity=1), backend)
    with pytest.raises(ValueError, match="backend field"):
        _runtime(cfg, model, dict(backend, path="wrong"))
    with pytest.raises(ValueError, match="max_model_len"):
        _runtime(cfg, model, dict(max_model_len=False))
    for bad in [{"dtype": "float32"}, {"max_model_len": True}, {"max_model_len": 0}]:
        with pytest.raises(ValueError):
            _runtime(dict(cfg, runtime=bad), model, backend)


def test_phase_fields(tmp_path):
    base = read(X / "base.json")
    for key in ("seeds", "reasoning_budgets_per_query"):
        base.pop(key, None)
    for file, split in [
        ("collect.json", "collection"),
        ("train/greedy_finish.json", "training"),
        ("main.json", "development"),
    ]:
        cfg = {**base, **read(X / file), "schema_version": 3}
        cfg.pop("base")
        path = tmp_path / file.replace("/", "-")
        write(path, cfg)
        if split == "development":
            with pytest.raises(ValueError, match="seeds"):
                resolve(path)
        else:
            assert "seeds" not in resolve(path, split=split)


def test_clipped_eos():
    from vbl_experiments.trajectories.schema import project

    draw = dict(length=3, token_ids=[8, 9, 10], text="future", eos=True)
    for cap in (2, 3, 4):
        item = project({"draws": [draw]}, 1, cap)["draws"][0]
        assert item["eos"] == (cap >= 3)
        assert ("text" in item) == (cap >= 3)
    assert not project({"draws": [dict(draw, eos=False)]}, 1, 3)["draws"][0]["eos"]


def test_preflight_reserve():
    from types import SimpleNamespace

    from vbl.models.context import ContextWindow
    from vbl_experiments.limits import check_context

    cfg = resolve(X / "main.json", inspection=True)
    cfg["model"]["output_protocol"] = {"mode": "tagged", "start": "<x>", "end": "</x>"}

    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text)

    adapter = SimpleNamespace(
        context_window=ContextWindow(600, "test", 600, None, None), tokenizer=Tokenizer()
    )
    check_context(cfg, adapter, 10, 256)
    with pytest.raises(ValueError, match="answer reserve"):
        check_context(cfg, adapter, 80, 512)


@pytest.mark.parametrize(
    "name,context,raw,pred,cap,interval",
    [
        ("qwen2.5-1.5b-instruct", 2048, 1024, 512, 512, 16),
        ("deepseek-r1-distill-qwen-1.5b", 4096, 3072, 2048, 1536, 32),
    ],
)
def test_profiles(name, context, raw, pred, cap, interval):
    from vbl_experiments.config import component_config
    from vbl_policies.registry import LEARNED, METHODS

    x = X.parent / name
    with pytest.raises(ValueError, match="reasoning_budgets_per_query"):
        resolve(x / "main.json")
    cfg = resolve(x / "main.json", budgets=[64])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    assert cfg["model"]["max_model_len"] == context
    assert cfg["workflow"]["reasoning_hard_cap"] == cap
    assert cfg["task"]["contract"] == "numeric_final@1"
    source = resolve(x / "collect.json", split="collection")
    assert source["collection"]["hard_cap"] == raw
    for method in LEARNED:
        t = resolve(x / "train" / f"{method}.json", split="training")
        spec = component_config("predictors/" + method, name)
        assert t["trajectory_version"] == source["version"]
        assert (spec["model"], spec["interval"], spec["data"]["hard_cap"]) == (name, interval, pred)


def test_v2_migration(tmp_path):
    cfg = {**read(X / "base.json"), **read(X / "main.json")}
    cfg.pop("base")
    cfg.update(schema_version=2, task="numeric", reasoning_budgets_per_query=[64])
    write(tmp_path / "bad", cfg)
    with pytest.raises(ValueError, match="unknown configuration"):
        resolve(tmp_path / "bad")
    cfg.pop("runtime")
    cfg.pop("workflow_overrides")
    write(tmp_path / "legacy", cfg)
    old = resolve(tmp_path / "legacy")
    assert old["task"]["contract"] == "numeric_boxed@1"
    assert old["workflow"]["reasoning_hard_cap"] == 256


def test_chat_template_kwargs_config_and_protocol():
    from vbl_experiments.config import component_config, generation_protocol
    from vbl_workflows import OutputProtocol

    cfg = dict(schema_version=3, workflow=dict(reasoning_hard_cap=256))
    backend = dict(max_model_len=2048)
    valid = _runtime(
        cfg,
        dict(path="llm/M", dtype="bfloat16", chat_template_kwargs={"enable_thinking": False}),
        backend,
    )
    assert valid["chat_template_kwargs"] == {"enable_thinking": False}
    with pytest.raises(ValueError, match="chat_template_kwargs"):
        _runtime(cfg, dict(chat_template_kwargs={"tokenize": True}), backend)

    base = resolve(X / "main.json", inspection=True)
    original_fp = generation_protocol(base)
    with_empty = {**base, "model": {**base["model"], "chat_template_kwargs": {}}}
    assert generation_protocol(with_empty) == original_fp

    think = {**base, "model": {**base["model"], "chat_template_kwargs": {"enable_thinking": True}}}
    nothink = {
        **base,
        "model": {**base["model"], "chat_template_kwargs": {"enable_thinking": False}},
    }
    assert generation_protocol(think) != original_fp
    assert generation_protocol(think) != generation_protocol(nothink)

    for name, expected in (("qwen3-8b", True), ("qwen3-8b-nothink", False)):
        spec = component_config("models", name)
        assert spec["path"] == "llm/Qwen3-8B"
        assert spec["dtype"] == "bfloat16"
        assert spec["chat_template_kwargs"] == {"enable_thinking": expected}
        assert OutputProtocol.from_config(spec) == OutputProtocol("<think>", "</think>")


@pytest.mark.parametrize(
    "name,thinking,context,raw,pred,cap,interval,draws,gain_interval,gain_draws",
    [
        ("qwen3-8b", True, 8192, 6144, 4096, 4096, 128, 6, 256, 3),
        ("qwen3-8b-nothink", False, 4096, 2048, 2048, 1536, 64, 8, 128, 4),
    ],
)
def test_math500_qwen3_profiles(
    name, thinking, context, raw, pred, cap, interval, draws, gain_interval, gain_draws
):
    from vbl_experiments.config import component_config
    from vbl_policies.registry import LEARNED, METHODS

    x = ROOT / "experiments/math500" / name
    with pytest.raises(ValueError, match="reasoning_budgets_per_query"):
        resolve(x / "main.json")
    cfg = resolve(x / "main.json", budgets=[256])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    by_policy = {m["policy"]: m for m in cfg["methods"]}
    assert by_policy["round_robin"]["options"] == {"quantum": interval}
    assert by_policy["live_gain"]["options"] == {"quantum": gain_interval}
    assert cfg["model"]["backend"] == "vllm"
    assert cfg["model"]["backend_profile"] == "vllm-8b"
    assert cfg["model"]["gpu_memory_utilization"] == 0.75
    assert cfg["model"]["resident_capacity"] == 16
    assert cfg["model"]["max_model_len"] == context
    assert cfg["model"]["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert cfg["workflow"]["reasoning_hard_cap"] == cap
    assert cfg["workflow"]["finalization_mode"] == "prompt_only"
    assert cfg["workflow"]["answer_budget"] == {"mode": "guaranteed", "max_tokens": 64}
    assert cfg["task"]["contract"] == "math_boxed@1"
    assert cfg["evaluation"]["method"] == "math_equivalence"
    source = resolve(x / "collect.json", split="collection")
    assert source["collection"]["hard_cap"] == raw
    assert source["collection"]["samples_per_question"] == draws
    for method in LEARNED:
        t = resolve(x / "train" / f"{method}.json", split="training")
        spec = component_config("predictors/" + method, name + "-math500")
        assert t["trajectory_version"] == source["version"]
        exp_interval = gain_interval if method in ("greedy_gain", "live_gain") else interval
        exp_draws = gain_draws if method in ("greedy_gain", "live_gain") else draws
        assert (
            spec["model"],
            spec["interval"],
            spec["data"]["hard_cap"],
            spec["data"]["draws_per_question"],
        ) == (name, exp_interval, pred, exp_draws)


@pytest.mark.parametrize(
    "name,chat_template_kwargs",
    [
        ("deepseek-r1-distill-llama-8b", {}),
        ("qwen3-8b", {"enable_thinking": True}),
    ],
)
def test_mbpp_profiles(name, chat_template_kwargs):
    from vbl_experiments.config import component_config
    from vbl_policies.registry import LEARNED, METHODS
    from vbl_workflows import OutputProtocol

    x = ROOT / "experiments/mbpp" / name
    with pytest.raises(ValueError, match="reasoning_budgets_per_query"):
        resolve(x / "main.json")
    cfg = resolve(x / "main.json", budgets=[512])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    by_policy = {m["policy"]: m for m in cfg["methods"]}
    assert by_policy["round_robin"]["options"] == {"quantum": 128, "capacity": 8}
    assert by_policy["greedy_finish"]["options"] == {"quantum": 128, "capacity": 8}
    assert by_policy["live_finish"]["options"] == {"quantum": 128, "capacity": 8}
    assert by_policy["live_correct"]["options"] == {"quantum": 128, "capacity": 8}
    assert by_policy["live_gain"]["options"] == {"quantum": 256, "capacity": 8}
    assert cfg["model"]["backend"] == "vllm"
    assert cfg["model"]["backend_profile"] == "vllm-8b"
    assert cfg["model"]["gpu_memory_utilization"] == 0.75
    assert cfg["model"]["resident_capacity"] == 16
    assert cfg["model"]["max_model_len"] == 8192
    assert cfg["model"].get("chat_template_kwargs", {}) == chat_template_kwargs
    assert OutputProtocol.from_config(cfg["model"]) == OutputProtocol("<think>", "</think>")
    assert cfg["workflow"]["reasoning_hard_cap"] == 4096
    assert cfg["workflow"]["finalization_mode"] == "prompt_only"
    assert cfg["workflow"]["answer_budget"] == {"mode": "guaranteed", "max_tokens": 64}
    assert cfg["task"]["contract"] == "code_python@1"
    assert cfg["evaluation"]["method"] == "code_execution"
    source = resolve(x / "collect.json", split="collection")
    assert source["collection"]["splits"] == {"train": 120, "validation": 43}
    assert source["collection"]["samples_per_question"] == 16
    assert source["collection"]["hard_cap"] == 4096
    for method in LEARNED:
        t = resolve(x / "train" / f"{method}.json", split="training")
        spec = component_config("predictors/" + method, name + "-mbpp")
        assert t["trajectory_version"] == source["version"]
        assert spec["model"] == name
        assert spec["data"]["draws_per_question"] == 16
        assert spec["data"]["hard_cap"] == 4096
        assert spec["interval"] == (256 if method in ("greedy_gain", "live_gain") else 128)


def test_commonsenseqa_qwen3_nothink_profile():
    from vbl_experiments.config import component_config
    from vbl_policies.registry import LEARNED, METHODS
    from vbl_workflows import OutputProtocol

    name = "qwen3-8b-nothink"
    x = ROOT / "experiments/commonsenseqa" / name
    with pytest.raises(ValueError, match="reasoning_budgets_per_query"):
        resolve(x / "main.json")
    cfg = resolve(x / "main.json", budgets=[128])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    assert cfg["model"]["backend"] == "vllm"
    assert cfg["model"]["backend_profile"] == "vllm-8b"
    assert cfg["model"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert OutputProtocol.from_config(cfg["model"]) == OutputProtocol("<think>", "</think>")
    assert cfg["workflow"]["finalization_mode"] == "constrained"
    assert cfg["workflow"]["answer_budget"] == {"mode": "guaranteed", "max_tokens": 4}
    assert cfg["task"]["contract"] == "choice_abcde@1"
    assert cfg["evaluation"]["method"] == "choice_exact"
    source = resolve(x / "collect.json", split="collection")
    assert source["collection"]["splits"] == {"train": 6000, "validation": 700}
    for method in LEARNED:
        t = resolve(x / "train" / f"{method}.json", split="training")
        spec = component_config("predictors/" + method, name + "-commonsenseqa")
        assert t["trajectory_version"] == source["version"]
        assert spec["model"] == name
        assert spec["data"]["hard_cap"] <= source["collection"]["hard_cap"]


@pytest.mark.parametrize(
    "name,chat_template_kwargs,context,raw,cap,interval,draws,gain_interval,gain_draws",
    [
        ("qwen3-8b-nothink", {"enable_thinking": False}, 4096, 2048, 1536, 64, 8, 128, 4),
        ("deepseek-r1-distill-llama-8b", {}, 6144, 4096, 4096, 128, 4, 256, 2),
    ],
)
def test_mmlu_pro_profiles(
    name, chat_template_kwargs, context, raw, cap, interval, draws, gain_interval, gain_draws
):
    from vbl_experiments.config import component_config
    from vbl_policies.registry import LEARNED, METHODS
    from vbl_workflows import OutputProtocol

    x = ROOT / "experiments/mmlu_pro" / name
    with pytest.raises(ValueError, match="reasoning_budgets_per_query"):
        resolve(x / "main.json")
    cfg = resolve(x / "main.json", budgets=[256, 512, 768])
    assert tuple(m["policy"] for m in cfg["methods"]) == METHODS
    by_policy = {m["policy"]: m for m in cfg["methods"]}
    assert by_policy["round_robin"]["options"] == {"quantum": interval, "capacity": 8}
    assert by_policy["greedy_finish"]["options"] == {"quantum": interval, "capacity": 8}
    assert by_policy["live_finish"]["options"] == {"quantum": interval, "capacity": 8}
    assert by_policy["live_correct"]["options"] == {"quantum": interval, "capacity": 8}
    assert by_policy["live_gain"]["options"] == {"quantum": gain_interval, "capacity": 8}
    assert cfg["model"]["backend"] == "vllm"
    assert cfg["model"]["backend_profile"] == "vllm-8b-24g"
    assert cfg["model"]["gpu_memory_utilization"] == 0.9
    assert cfg["model"]["resident_capacity"] == 16
    assert cfg["model"]["max_model_len"] == context
    assert cfg["model"].get("chat_template_kwargs", {}) == chat_template_kwargs
    assert OutputProtocol.from_config(cfg["model"]) == OutputProtocol("<think>", "</think>")
    assert cfg["workflow"]["reasoning_hard_cap"] == cap
    assert cfg["workflow"]["finalization_mode"] == "constrained"
    assert cfg["workflow"]["answer_budget"] == {"mode": "guaranteed", "max_tokens": 4}
    assert cfg["task"]["contract"] == "choice_abcdefghij@1"
    assert cfg["evaluation"]["method"] == "choice_exact"
    assert cfg["evaluation"]["choices"] == list("ABCDEFGHIJ")
    source = resolve(x / "collect.json", split="collection")
    assert source["collection"]["splits"] == {"train": 2000, "validation": 350}
    assert source["collection"]["samples_per_question"] == draws
    assert source["collection"]["hard_cap"] == raw
    for method in LEARNED:
        t = resolve(x / "train" / f"{method}.json", split="training")
        spec = component_config("predictors/" + method, name + "-mmlu_pro")
        assert t["trajectory_version"] == source["version"]
        exp_interval = gain_interval if method in ("greedy_gain", "live_gain") else interval
        exp_draws = gain_draws if method in ("greedy_gain", "live_gain") else draws
        assert (
            spec["model"],
            spec["interval"],
            spec["data"]["hard_cap"],
            spec["data"]["draws_per_question"],
        ) == (name, exp_interval, raw, exp_draws)
