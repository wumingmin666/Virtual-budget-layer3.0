import json
import time

import pytest

from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.errors import EventGap
from vbl.observation import JsonlRecorder


def setup(capacity=16384):
    r = VBLRuntime()
    r.register_backend("f", FakeBackend())
    r.create_pool(PoolSpec("p", 20, "f", event_capacity=capacity))
    r.add_query(QuerySpec("q", "p", 20), FakeRequest(length=10))
    return r


def test_bounded_writer_no_missing_events(tmp_path):
    r = setup()
    file = tmp_path / "events.jsonl"
    with JsonlRecorder(r, "p", file, capacity=1) as recorder:
        r.apply("p", Grant("q", 20))
        for _ in range(10):
            r.step("f")
            recorder.flush_boundary()
    events = [json.loads(line) for line in file.read_text().splitlines()]
    assert [e["sequence"] for e in events] == list(range(1, r.snapshot("p").event_sequence + 1))
    tokens = [e for e in events if e["kind"] == "tokens_committed"]
    assert sum(e["payload"]["token_count"] for e in tokens) == 10


def test_decisions_copy_at_enqueue_and_events_keep_original_payload(tmp_path):
    r = setup()
    file = tmp_path / "events.jsonl"
    with JsonlRecorder(r, "p", file, capacity=1) as recorder:
        r.apply("p", Grant("q", 2))
        decision = {"selected": ["q"], "diagnostics": {"score": 3}}
        recorder.record_decision(decision)
        decision["selected"].append("changed")
        decision["diagnostics"]["score"] = 99
        r.step("f")
        recorder.flush_boundary()
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    saved = next(row for row in rows if row["type"] == "decision")
    assert saved == {"type": "decision", "selected": ["q"], "diagnostics": {"score": 3}}
    token = next(row for row in rows if row.get("kind") == "tokens_committed")
    assert token["payload"]["token_ids"] == [100]


def test_journal_gap_is_visible_to_recorder(tmp_path):
    r = setup(8)
    recorder = JsonlRecorder(r, "p", tmp_path / "events.jsonl")
    r.apply("p", Grant("q", 20))
    for _ in range(10):
        r.step("f")
    with pytest.raises(EventGap):
        recorder.flush_boundary()
    with pytest.raises(EventGap):
        recorder.close()


def test_disk_failure_is_visible(tmp_path):
    r = setup()
    directory = tmp_path / "not-a-file"
    directory.mkdir()
    recorder = JsonlRecorder(r, "p", directory)
    deadline = time.monotonic() + 2
    while recorder._error is None and time.monotonic() < deadline:
        time.sleep(0.001)
    with pytest.raises(OSError, match="persistence failed"):
        recorder.close()
