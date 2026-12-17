"""Explicit initial-state capability for scheduling tests without model dependencies."""

from dataclasses import replace

import pytest

from vbl.backends import FakeBackend
from vbl.models import FeatureBatch, FeatureSpec
from vbl_tasks import NumericTask, TaskInput


class InitialBackend(FakeBackend):
    def __init__(self, lengths):
        super().__init__()
        self.capabilities = replace(self.capabilities, model_features=(FeatureSpec(2),))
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
