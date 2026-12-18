import pytest

from tools.analysis.summarize import summarize
from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_experiments.config import resolve
from vbl_experiments.dataset import load_data
from vbl_experiments.execution import run_cell
from vbl_experiments.manifest import ROOT, comparison_identity, digest, identity, write
from vbl_experiments.protocol import EDITION, batch_identity
from vbl_policies import build_factory
from vbl_tasks import NumericTask
from vbl_workflows import ScriptedModelAdapter

DEFAULT = ROOT / "experiments/gsm8k/qwen2.5-1.5b-instruct/main.json"


def test_partial_comparison_and_digest(tmp_path):
    cfg = resolve(DEFAULT, budgets=[128, 192])
    inputs = tmp_path / "data.jsonl"
    inputs.write_text('{"id":"A","question":"q","answer":"#### 1"}\n')
    cfg["dataset"].update(path=str(inputs), sha256=digest(inputs), samples=1)
    cfg["workflow"]["finalization_mode"] = "prompt_only"
    cfg.update(seeds=[0], reasoning_budgets_per_query=[16])
    cfg.update(edition=EDITION, methods=[dict(policy="fixed"), dict(policy="round_robin")])
    manifest = dict(
        layout="runs",
        experiment_id="new",
        setting=cfg,
        setting_sha256=identity(cfg),
        methods={"fixed": {}, "round_robin": {}},
        dependencies={"vllm": "test"},
    )
    batches, refs = load_data(cfg)
    manifest.update(sample_order=batch_identity(batches))
    manifest["comparison_sha256"] = comparison_identity(manifest)
    write(tmp_path / "manifest.json", manifest)
    with VBLRuntime(FakeBackend()) as rt:
        for method in manifest["methods"]:
            run_cell(
                rt,
                ScriptedModelAdapter({"A": "?" * 20}, {"A": "1"}),
                NumericTask(),
                batches,
                refs,
                {**manifest, "policy": method},
                tmp_path / "runs" / method,
                16,
                0,
                build_factory(method),
            )
            if method == "fixed":
                assert summarize(tmp_path)["missing"] == ["runs/round_robin/budget-16/seed-0"]
    write(
        tmp_path / "completed.json",
        dict(setting_sha256=identity(cfg), cells=2, experiment_id="new"),
    )
    result = summarize(tmp_path)
    assert result["status"] == "complete" and result["groups"]["16"]["fixed"]["accuracy"] == 1
    assert result["groups"]["16"]["round_robin"]["delta_vs_fixed_pp"] == 0
    assert result["groups"]["16"]["fixed"]["delta_vs_round_robin_pp"] == 0
    manifest["methods"]["fixed"] = {"changed": True}
    (tmp_path / "manifest.json").unlink()
    write(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="invalid cell identity"):
        summarize(tmp_path)
    manifest["methods"]["fixed"] = {}
    (tmp_path / "manifest.json").unlink()
    write(tmp_path / "manifest.json", manifest)
    (tmp_path / "runs/fixed/budget-16/seed-0/predictions.jsonl").write_text("")
    with pytest.raises(ValueError):
        summarize(tmp_path)
