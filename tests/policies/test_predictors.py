import subprocess
import sys

import pytest

from vbl import VBLRuntime
from vbl_datasets import GSM8KAdapter
from vbl_experiments.dataset import questions
from vbl_tasks import NumericTask
from vbl_workflows import ReasoningWorkflow, ScriptedModelAdapter


def example(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        '{"id":"A","question":"a","answer":"#### 4"}\n{"id":"B","question":"b","answer":"#### 5"}\n'
    )
    return GSM8KAdapter(path, split="train")


def test_question_set(tmp_path):
    data = list(example(tmp_path).iter_batches(1))
    assert questions(data) == questions(list(reversed(data)))
    assert questions(data[:1]) != questions(data)
    with pytest.raises(ValueError):
        questions(data + data)
    with pytest.raises(ValueError):
        questions(GSM8KAdapter(tmp_path / "train.jsonl").iter_batches(2))


def test_label_changes_training_fingerprint_but_not_online_inputs(tmp_path, initial_backend):
    from vbl_policies.live_correct import LiveCorrectPolicy

    batches = list(example(tmp_path).iter_batches(2))
    path = tmp_path / "train.jsonl"
    path.write_text(path.read_text().replace("#### 4", "#### 999"))
    changed = list(GSM8KAdapter(path, split="train").iter_batches(2))
    assert questions(batches)["dataset_sha256"] != questions(changed)["dataset_sha256"]

    class Observe:
        cap = 8
        interval = 4

        def predict(self, values):
            seen.append(values)
            return [[0.5, 0.5] for _ in values]

    with VBLRuntime(initial_backend("ab")) as rt:
        wf = ReasoningWorkflow(
            rt,
            ScriptedModelAdapter({"A": "?" * 20, "B": "!" * 20}),
            NumericTask(),
            reasoning_policy_factory=LiveCorrectPolicy(Observe(), 4),
        )
        runs = []
        for batch in (batches[0], changed[0]):
            seen = []
            result = wf.run(batch.inputs, reasoning_budget=8, reasoning_hard_cap=8)
            runs.append((seen, [p.reasoning.granted for p in result.predictions]))
        assert runs[0] == runs[1] and runs[0][0]


def test_exact_probes(tmp_path, saved_draws):
    batch = next(example(tmp_path).iter_batches(2))
    rows = saved_draws(batch, {"A": r"\boxed{4}", "B": "?" * 30}, {"A": "7", "B": "5"})
    samples = [row["draws"][0] for row in rows]
    assert samples[0]["tokens"] == tuple(map(ord, r"\boxed{4}"))
    assert samples[0]["sources"][-1] == "natural"
    assert rows[1]["draws"][1]["requests"] == 4
    assert samples[0]["success"] == [0, 0, 0, 1, 1]
    assert samples[1]["success"] == [1] * 5 and not samples[1]["eos"]


def test_no_training_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,vbl_policies\n"
            "assert not {'numpy','torch','transformers'} & sys.modules.keys()",
        ],
        check=True,
    )
