import json
import math
from collections import Counter

import pytest

from tools.analysis.metrics import aggregate, changes, current, metrics
from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_experiments.config import resolve
from vbl_experiments.dataset import load_data
from vbl_experiments.execution import run_cell
from vbl_experiments.manifest import ROOT, digest, read
from vbl_tasks import NumericTask
from vbl_workflows import ScriptedModelAdapter

DEFAULT = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct/main.json"


def test_main_matrix_and_validation(tmp_path):
    cfg = resolve(DEFAULT, budgets=[128, 192])
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["reasoning_budgets_per_query"] == [128, 192]
    assert cfg["workflow"]["answer_sampling"]["temperature"] == 0
    assert cfg["workflow"]["answer_budget"] == {"mode": "guaranteed", "max_tokens": 16}
    assert cfg["task"]["contract"] == "numeric_final@1"
    path = tmp_path / "experiment.json"
    path.write_text(
        json.dumps(
            {**read(DEFAULT), "base": str(DEFAULT.parent / read(DEFAULT)["base"]), "seeds": [0, 0]}
        )
    )
    with pytest.raises(ValueError, match="seeds"):
        resolve(path)
    path.write_text(
        json.dumps(
            {
                **read(DEFAULT),
                "base": str(DEFAULT.parent / read(DEFAULT)["base"]),
                "reasoning_budgets_per_query": [600],
            }
        )
    )
    with pytest.raises(ValueError, match="hard cap"):
        resolve(path)


def test_fixed_cell_and_offline_analysis(tmp_path):
    cfg = resolve(DEFAULT, budgets=[128, 192])
    data = tmp_path / "tiny.jsonl"
    data.write_text('{"question":"test","answer":"#### 5"}\n' * 3)
    cfg["dataset"].update(path=str(data), samples=3, sha256=digest(data), dataset_id="tiny")
    cfg["batch_size"] = 2
    cfg["workflow"]["finalization_mode"] = "prompt_only"  # No constrained decoding on Fake.
    batches, refs = load_data(cfg)
    model = ScriptedModelAdapter(
        {"line-1": r"\boxed{5}", "line-2": "?", "line-3": "?" * 180},
        {"line-2": "5", "line-3": "340/500,400,320,"},
    )
    manifest = {"setting": cfg, "setting_sha256": "tiny", "dependencies": {"vllm": "test"}}
    with VBLRuntime(FakeBackend()) as runtime:
        run_cell(runtime, model, NumericTask(), batches, refs, manifest, tmp_path, 128, 1)
    path = tmp_path / "budget-128/seed-1"
    details = []
    cell, scores = current(path, 128, 1, "tiny", diagnostics=details)
    assert scores == {"line-1": 1, "line-2": 1, "line-3": 0}
    assert cell["reasoning_budget"] == 3 * 128 and cell["answer_budget"] == 3 * 16
    assert cell["natural_eos"] == 2 and cell["eos_forced"] == 1
    assert cell["eos_forced_correct"] == cell["eos_forced_without_box"] == 1
    assert cell["reasoning_correct"] == 1 and cell["forced_correct"] == 1
    assert cell["answer_at_cap"] == 1 and cell["valid"] == 2
    assert [(d["sample_id"], d["status"]) for d in details] == [("line-3", "invalid_format")]
    assert metrics(cell)["forced_accuracy"] == 0.5
    totals = read(path / "workflow_summary.json")["totals"]
    for stage in ("reasoning", "answer"):
        assert 0 < cell[f"{stage}_runner_seconds"] <= totals[f"{stage}_seconds"]
    with pytest.raises(ValueError, match="inconsistent"):
        current(path, 128, 0, "tiny")
    data.write_text("")
    with pytest.raises(ValueError, match="fingerprint"):
        load_data(cfg)


def test_comparison_uses_pooled_cost_and_sample_deviation():
    base = dict.fromkeys(
        "natural_eos eos_forced eos_forced_correct eos_forced_without_box "
        "forced forced_correct answer_at_cap answer_prefill "
        "reasoning_runner_seconds answer_runner_seconds answer_tokens".split(),
        0,
    )
    base.update(samples=2, valid=2, reasoning_valid=2, reasoning_budget=20, answer_budget=4)
    rows = []
    for correct, tokens in ((0, 10), (2, 20)):
        row = dict(base, correct=correct, reasoning_correct=correct, reasoning_tokens=tokens)
        rows.append({**row, **metrics(row)})
    summary = aggregate(rows)
    assert summary["accuracy_sd_pp"] == pytest.approx(100 / math.sqrt(2))
    assert summary["correct_per_1k"] == pytest.approx(2000 / 30)
    assert summary["forced_accuracy"] is None
    assert changes(Counter(a=1, b=0, c=2), Counter(a=1, b=3, c=0)) == {
        "improved": 1,
        "unchanged": 1,
        "worse": 1,
        "net_correct": 1,
    }
    with pytest.raises(ValueError):
        changes({"a": 0}, {"b": 1})
