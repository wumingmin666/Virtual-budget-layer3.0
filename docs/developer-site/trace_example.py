"""Observe a complete RoundRobin batch without modifying the backend."""

from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner, RunState
from vbl_policies import RoundRobinPolicy


def run():
    with VBLRuntime(FakeBackend()) as rt:
        rt.create_pool(PoolSpec("p", 8))
        for qid, length in (("A", 3), ("B", 10)):
            rt.add_query(QuerySpec(qid, "p", 10), FakeRequest(length))

        policy = RoundRobinPolicy(quantum=2, capacity=1)
        sub = rt.subscribe("p", after=0)
        try:
            with Runner(rt, "p", policy) as runner:
                state = runner.run()
            snapshot = rt.snapshot("p")
            events = sub.drain(until=snapshot.event_sequence)
        finally:
            sub.close()

        assert state is RunState.BUDGET_EXHAUSTED
        assert snapshot.invariant_total == snapshot.consumed == 8
        for qid, count in (("A", 3), ("B", 5)):
            result = rt.result(qid)
            assert len(result.token_ids) == snapshot.queries[qid].consumed == count
            assert result.prefill_count == 1
        return events


if __name__ == "__main__":
    for event in run():
        print(event.sequence, event.control_version, event.kind, event.query_id)
