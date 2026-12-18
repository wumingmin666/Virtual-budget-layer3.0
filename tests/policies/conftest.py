"""Explicit initial-state capability for scheduling tests without model dependencies."""

from dataclasses import replace

import pytest

from vbl.backends import FakeBackend
from vbl.models import FeatureBatch, FeatureSpec
from vbl_tasks import NumericTask, TaskInput


class InitialBackend(FakeBackend):
    def __init__(self, lengths):
        super().__init__()
        self.capabilities = replace(
            self.capabilities, sample_recovery=True, model_features=(FeatureSpec(2),)
        )
        self.lengths = lengths
        self.reads = []
        self.offset = 0

    def observe(self, rows):
        self.reads.append(rows)
        assert all(r.expected_consumed == 0 and not self._states[r.query_id].output for r in rows)
        positions = tuple(n - 1 + self.offset for n in self.lengths)
        return FeatureBatch(rows, positions, [[i, n] for i, n in enumerate(self.lengths)])


@pytest.fixture
def initial_backend():
    def factory(ids):
        prompts = [NumericTask().build_prompt(TaskInput(k, {"question": k})) for k in ids]
        return InitialBackend([len((p.system_prompt or "") + p.content) for p in prompts])

    return factory


@pytest.fixture
def saved_draws(monkeypatch):
    """Feed frozen token sequences to the offline labellers without a reasoning backend."""
    from vbl_experiments.manifest import ROOT, read
    from vbl_experiments.training.answers import OfflineAnswers
    from vbl_policies.common.answer_data import merge, probe_batch, score_batch
    from vbl_policies.live_correct.training import natural_labels
    from vbl_workflows import ScriptedModelAdapter

    def label(batch, scripts, answers=None):
        adapter = ScriptedModelAdapter({}, answers)
        monkeypatch.setattr("vbl_experiments.runner.engine", lambda *_: (FakeBackend(), adapter))
        monkeypatch.setattr(
            "vbl_experiments.training.answers.batches_for",
            lambda split, *_: [batch] if split == "train" else [],
        )
        cfg = dict(
            splits=dict(train="train", validation="validation"),
            batch_size=4,
            task=read(ROOT / "configs/tasks/numeric.json"),
            evaluation={},
            workflow=read(ROOT / "configs/workflows/reasoning.json"),
        )
        cfg["workflow"]["finalization_mode"] = "prompt_only"
        meta = dict(
            hard_cap=16,
            interval=4,
            samples_per_question=2,
            partition=dict(replay=[]),
            train_count=len(batch.inputs),
            validation_count=0,
            answer_requests=0,
            answer_tokens=0,
        )
        service = OfflineAnswers(cfg, adapter, meta, False)
        rows = []
        for i, item in enumerate(batch.inputs):
            text = scripts[item.sample_id]
            prompt, _ = service.io.render(service.task.build_prompt(item))
            tokens = tuple(map(ord, text[:16]))
            draws = [
                dict(seed=2 * i + j, length=len(tokens), tokens=tokens, eos=len(text) <= 16)
                for j in range(2)
            ]
            rows.append(dict(sample_id=item.sample_id, prompt=prompt, draws=draws))
        if answers is None:
            merge(rows, natural_labels(rows, service))
        else:
            with service.finalizer() as run:
                merge(rows, probe_batch(rows, meta, run))
            merge(rows, score_batch(rows, service))
            assert meta["answer_requests"] == sum(d["requests"] for r in rows for d in r["draws"])
        return rows

    return label


@pytest.fixture
def fit_initial(tmp_path):
    """Run a prompt-based head on the train/selection subset with a tiny test encoder."""
    from importlib import import_module

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    from vbl.models import LAST_HIDDEN, FeatureSpec
    from vbl_experiments.resources import roots
    from vbl_experiments.training.preparation import Preparation
    from vbl_policies.common.eos_labels import targets
    from vbl_policies.common.initial_data import initial_states
    from vbl_policies.greedy_gain.training.labels import outcomes

    def fit(records, meta, encoder, size):
        method = import_module(f"vbl_policies.{meta['method_id']}.training")
        meta.update(
            train_count=len(records["train"]),
            source_version="v1",
            feature_spec=FeatureSpec(2).identity(),
            source_sha256="a" * 64,
            caches={},
            dataset_id="d",
            model_id="m",
            smoke=True,
        )
        ctx = Preparation(roots({"artifact_root": tmp_path}), meta, tmp_path, size)
        rows = records["train"] + [
            r for r in records["validation"] if r["sample_id"] in meta["partition"]["selection"]
        ]
        x, cache = initial_states(rows, ctx, lambda *_: encoder, LAST_HIDDEN)
        if meta["method_id"] == "greedy_gain":
            y = outcomes(rows, meta)
        else:
            y = targets(rows, meta["hard_cap"], meta["interval"], meta["samples_per_question"])
        return method.fit_prepared(tmp_path, (x.float(), y, cache), meta, meta.get("fit", {}))

    return fit
