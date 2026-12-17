import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vbl import VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_datasets import JsonlAdapter, Reference
from vbl_evaluation import Evaluator, NumericScorer
from vbl_tasks import NumericAnswerContract, NumericTask, SampleKey, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, RunWriter, ScriptedModelAdapter


@pytest.fixture
def archived(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "problem": "q",
                    "solution": 1 if i < 4 else None,
                    "analysis": "label-only-marker",
                }
            )
            + "\n"
            for i in range(5)
        )
    )
    dataset = JsonlAdapter(path, solution_field="analysis")
    model = ScriptedModelAdapter(
        {"0": r"\boxed{1.00005}", "1": r"\boxed{2}", "2": "?", "3": "?", "4": r"\boxed{3}"},
        {"2": "1", "3": "?"},
    )
    root = tmp_path / "predictions"
    predictions = []
    references = []
    with VBLRuntime(FakeBackend()) as rt, RunWriter(root) as writer:
        wf = ReasoningWorkflow(
            rt,
            model,
            NumericTask(),
            answer_budget=AnswerBudget.guaranteed(4),
            event_dir=root / "events",
        )
        for batch in dataset.iter_batches(2):
            result = wf.run(
                batch.inputs, total_budget=24 * len(batch.inputs), reasoning_hard_cap=20
            )
            writer.append(result)
            predictions.extend(result.predictions)
            references.extend(batch.references)
    return root, predictions, references


def test_metrics(archived, tmp_path):
    root, predictions, refs = archived
    evaluator = Evaluator()
    report = evaluator.evaluate(predictions, reversed(refs), total_budget=120)
    assert report.accuracy == 2 / 4
    assert report.metrics["reasoning_accuracy"] == 1 / 4
    assert report.metrics["final_valid_rate"] == 4 / 5
    assert report.metrics["forced_answer_rate"] == 2 / 5
    assert report.metrics["forced_answer_accuracy"] == 1 / 2
    assert report.scores[-1].correct is None and not report.scores[-1].scorable
    assert report.counts["missing_reference"] == 1
    assert not predictions[1].forced and not report.scores[1].correct
    assert predictions[3].forced and not report.scores[3].correct
    assert evaluator.evaluate_run(root, refs).metrics == report.metrics
    assert list(root.rglob("events.jsonl"))
    for artifact in root.rglob("*"):
        if artifact.is_file():
            assert "label-only-marker" not in artifact.read_text()
    summary = json.loads((root / "workflow_summary.json").read_text())
    assert [b["samples"] for b in summary["batches"]] == [2, 2, 1]
    before = hashlib.sha256((root / "predictions.jsonl").read_bytes()).digest()
    strict = Evaluator(NumericScorer(strict=True)).evaluate_run(root, refs)
    strict.save(tmp_path / "strict")
    assert strict.accuracy == 1 / 4
    assert hashlib.sha256((root / "predictions.jsonl").read_bytes()).digest() == before
    with pytest.raises(FileExistsError):
        strict.save(tmp_path / "strict")


def test_fresh_interpreter(archived):
    root, _, _ = archived
    code = """
import sys
from pathlib import Path
from vbl_datasets import JsonlAdapter
from vbl_evaluation import Evaluator
root=Path(sys.argv[1])
refs=[s.reference for s in JsonlAdapter(root.parent/'labels.jsonl') if s.reference]
assert Evaluator().evaluate_run(root,refs).accuracy==0.5
assert not {'torch','numpy','transformers','vllm','vbl_workflows','vbl'} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-S", "-c", code, str(root)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2] / "src")},
    )


def test_join_failures(archived):
    root, ps, refs = archived
    ev = Evaluator()
    assert ev.evaluate(ps, []).accuracy is None
    assert ev.evaluate(ps, [Reference(ps[0].key, "bad")]).counts["invalid_reference"] == 1
    extra = Reference(SampleKey("labels", "test", "extra"), "2")
    assert ev.evaluate(ps, [extra]).extra_references == (extra.key,)
    for preds, labels in (
        (ps + ps, refs),
        (ps, refs + refs),
        (ps, [Reference(SampleKey("other", "test", "1"), "1")]),
    ):
        with pytest.raises(ValueError):
            ev.evaluate(preds, labels)
    with pytest.raises(ValueError):
        with RunWriter(root.parent / "other") as writer:
            with VBLRuntime(FakeBackend()) as rt:
                result = ReasoningWorkflow(rt, ScriptedModelAdapter({"x": "?"}), NumericTask()).run(
                    [TaskInput("x", {"question": "q"})], total_budget=1, reasoning_hard_cap=1
                )
            writer.append(result)
            writer.append(result)


@pytest.mark.parametrize(
    "corruption", ["run_id", "schema_version", "truncated", "digest", "partial"]
)
def test_corrupt(archived, corruption):
    root, _, refs = archived
    path = root / "predictions.jsonl"
    rows = path.read_text().splitlines()
    if corruption == "partial":
        path = root / "workflow_summary.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "complete": False}))
    elif corruption == "digest":
        path.write_text(path.read_text().replace('"forced"', '"natural"'))
    elif corruption == "truncated":
        path.write_text("\n".join(rows[:-1]))
    else:
        rows[0] = json.dumps({**json.loads(rows[0]), corruption: "bad"})
        path.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        Evaluator().evaluate_run(root, refs)


@pytest.mark.parametrize("corruption", ["transfer", "balance", "total"])
def test_rescore_rejects_inconsistent_stage_ledger(archived, corruption):
    root, _, refs = archived
    path = root / "workflow_summary.json"
    summary = json.loads(path.read_text())
    batch = summary["batches"][0]
    if corruption == "transfer":
        batch["reasoning_tokens"] -= 1
        batch["answer_tokens"] += 1
    elif corruption == "balance":
        batch["unused_answer_budget"] += 1
    else:
        summary["totals"]["total_output_tokens"] += 1
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="mismatch"):
        Evaluator().evaluate_run(root, refs)


def test_failed_run(tmp_path):
    root = tmp_path / "failed"
    with VBLRuntime(FakeBackend()) as rt, RunWriter(root) as writer:
        wf = ReasoningWorkflow(
            rt, ScriptedModelAdapter({"x": FakeRequest(fail_at=0)}), NumericTask()
        )
        result = wf.run([TaskInput("x", {"question": "q"})], total_budget=2, reasoning_hard_cap=3)
        writer.append(result)
    with pytest.raises(ValueError, match="incomplete"):
        Evaluator().evaluate_run(root, [])
    with pytest.raises(ValueError, match="incomplete"):
        Evaluator().evaluate(result.predictions, [])


def test_tolerance_and_missing():
    a = NumericAnswerContract().resolve_final("0.00000001")
    assert NumericScorer().score(a, "0").correct
    assert not NumericScorer(strict=True).score(a, "0").correct
    assert NumericScorer().score(a, None).correct is None
    assert NumericScorer().score(a, "invalid").correct is None
    with pytest.raises(ValueError):
        NumericScorer(absolute_tolerance=-1)
