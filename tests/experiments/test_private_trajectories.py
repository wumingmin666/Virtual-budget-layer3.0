"""Only the raw records cross method boundaries."""

from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_experiments.resources import roots
from vbl_experiments.training.preparation import Preparation
from vbl_policies.common.answer_data import label_endpoints, probe_batch
from vbl_policies.live_correct.training import natural_labels
from vbl_tasks import AnswerResolution, NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter
from vbl_workflows.probe import restore_prefixes


def context(tmp_path, name="live_gain"):
    meta = dict(
        method_id=name,
        dataset_id="d",
        model_id="m",
        source_version="raw",
        source_sha256="hash",
        model_sha256="base",
        dataset_sha256="train",
        validation_sha256="val",
        samples_per_question=2,
        interval=2,
        hard_cap=6,
        train_count=1,
        smoke=True,
        caches={},
    )
    cfg = dict(
        task={},
        workflow={"answer_budget": {"max_tokens": 2}},
        model={"backend": "vllm"},
        evaluation={"strict": False},
    )
    return Preparation(roots({"artifact_root": tmp_path}), meta, tmp_path, 8, cfg)


def records():
    return [
        dict(
            sample_id=s,
            prompt=[7],
            draws=[
                dict(tokens=[1, 2, 3], eos=True, length=3, seed=i * 2),
                dict(tokens=[4, 5, 6, 7, 8, 9], eos=False, length=6, seed=i * 2 + 1),
            ],
        )
        for i, s in enumerate(("train", "selection"))
    ]


def test_restore_only_visible_ids_and_finalize_without_reasoning():
    task = NumericTask()
    item = TaskInput("q", {"question": "1+1"})
    # The adapter has no reasoning script. Generating reasoning would fail.
    with VBLRuntime(FakeBackend()) as runtime:
        flow = ReasoningWorkflow(
            runtime,
            ScriptedModelAdapter({}, {"q": "2"}),
            task,
            answer_budget=AnswerBudget.guaranteed(4),
        )
        prompt, _ = flow.executor.model.render(task.build_prompt(item))
        for text, expected in (("", True), ("partial", True), (r"\boxed{2}", False)):
            first = restore_prefixes(
                flow, [item], {"q": (prompt, tuple(map(ord, text)), False)}, 16
            )
            assert first.stage.rows["q"].text == text
            assert first.stage.consumed == 0
            result = flow.combine(
                first, flow.run_finalization(flow.select_candidates(first), first.plan)
            )
            assert result.predictions[0].forced == expected
            assert result.predictions[0].final_answer.canonical == "2"
        with pytest.raises(ValueError, match="wrong saved"):
            restore_prefixes(flow, [item], {"q": ([1], [], False)}, 16)
        runtime.assert_invariants()


def test_only_eos_supplies_natural_supervision():
    rows = records()
    calls = []

    def natural(sid, tokens):
        calls.append(sid)
        return AnswerResolution(
            sid == "train", "observed", canonical="2" if sid == "train" else None
        )

    labels = natural_labels(rows, SimpleNamespace(natural=natural, correct=lambda sid, a: False))
    assert calls == ["train", "selection"]
    assert labels[0][0]["natural_valid"] and labels[0][0]["natural_correct"] is False
    assert not labels[1][0]["natural_valid"] and labels[1][0]["natural_correct"] is None
    for row in labels:
        assert row[1]["natural_valid"] is row[1]["natural_correct"] is None


def test_probe_does_not_repeat_zero_or_terminal_and_preserves_pairing(tmp_path):
    calls = []

    def run(active):
        _, tokens, eos = active["train"]
        calls.append((tokens, eos))
        return {
            "train": (str(len(tokens)), "natural" if eos else "forced", 0 if eos else 1, not eos)
        }

    values = probe_batch(records()[:1], context(tmp_path).meta, run)[0]
    assert [len(x) for x, _ in calls] == [0, 2, 3, 2, 4, 6]
    assert [e for _, e in calls] == [False, False, True, False, False, False]
    assert values[0]["canonical"] == ["0", "2", "3", "3"]
    assert values[1]["canonical"] == ["0", "2", "4", "6"]
    assert sum(v["requests"] for v in values) == 5


def test_private_answer_reuse_rescore_and_isolation(tmp_path):
    calls = []

    @contextmanager
    def finalizer():
        def run(active):
            assert len(active) == 1  # train and selection must stay separate
            calls.append(next(iter(active)))
            return {s: ("1", "forced", 1, True) for s in active}

        yield run

    def prepare(ctx):
        ctx.answers = SimpleNamespace(
            finalizer=finalizer, correct=lambda sid, answer: not ctx.cfg["evaluation"]["strict"]
        )
        rows = records()
        label_endpoints(rows, ctx)
        return rows

    ctx = context(tmp_path)
    expected = prepare(ctx)
    assert len(calls) == 12 and ctx.meta["probe_cost"] == {"requests": 12, "spent_tokens": 12}
    assert prepare(ctx) == expected and len(calls) == 12
    caches = deepcopy(ctx.meta["caches"])
    assert all(c["hit"] for c in caches.values())
    ctx.cfg["evaluation"]["strict"] = True
    assert prepare(ctx)[0]["draws"][0]["success"] == [0] * 4
    assert len(calls) == 12 and ctx.meta["caches"]["answers"] == caches["answers"]
    assert not ctx.meta["caches"]["derived"]["hit"]
    other = context(tmp_path, "greedy_gain")
    assert prepare(other) == expected and len(calls) == 24
    assert all(other.meta["caches"][k]["id"] != v["id"] for k, v in caches.items())
    ctx.cfg["workflow"]["answer_budget"]["max_tokens"] = 3
    prepare(ctx)
    assert len(calls) == 36


def test_interrupted_private_batches_resume_and_authenticate(tmp_path):
    ctx = context(tmp_path)
    calls = []

    def interrupted(batch):
        calls.append(batch[0]["sample_id"])
        if len(calls) == 2:
            raise InterruptedError
        return [True]

    with pytest.raises(InterruptedError):
        list(ctx.batches("answers", {}, records(), interrupted))
    assert len(list(ctx.batches("answers", {}, records(), interrupted))) == 2
    assert calls == ["train", "selection", "selection"]
    next(tmp_path.rglob("000000.json")).write_text("[]")
    with pytest.raises(ValueError, match="changed private"):
        list(ctx.batches("answers", {}, records(), interrupted))
