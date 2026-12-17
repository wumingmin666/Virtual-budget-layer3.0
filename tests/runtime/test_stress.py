import random
import uuid
from concurrent.futures import ThreadPoolExecutor

from vbl import (
    CommandPlan,
    Grant,
    Hold,
    Lifecycle,
    Observation,
    Permit,
    PoolSpec,
    QuerySpec,
    Reclaim,
    Resume,
    Transfer,
    VBLRuntime,
)
from vbl.backends import FakeBackend, FakeRequest


def test_1000_query_random_commands_and_concurrent_settlement():
    r = VBLRuntime()
    r.register_backend("fake", FakeBackend())
    r.create_pool(PoolSpec("pool", 16000, "fake"))
    for i in range(1000):
        r.add_query(QuerySpec(str(i), "pool", 32), FakeRequest(length=32))
    r.apply_plan(
        CommandPlan(
            "initial",
            "pool",
            r.snapshot("pool").control_version,
            tuple(Grant(str(i), 8) for i in range(1000)),
        )
    )

    def control():
        rng = random.Random(123)
        for _ in range(400):
            snapshot = r.snapshot("pool")
            source, target = rng.sample(list(snapshot.queries), 2)
            op = rng.choice(
                (
                    Grant(target, 1),
                    Reclaim(source, 1),
                    Transfer(source, target, 1),
                    Hold(source),
                    Resume(source),
                )
            )
            command = CommandPlan(uuid.uuid4().hex, "pool", snapshot.control_version, (op,))
            first = r.apply_plan(command)
            assert r.apply_plan(command) == first

    def execute(partition):
        for round_id in range(8):
            for i in range(partition, 1000, 3):
                permit = r.gate.reserve(str(i))
                if isinstance(permit, Permit):
                    if (i + round_id) % 11 == 0:
                        first = r.gate.refund(permit.permit_id, "controlled failure")
                        assert r.gate.refund(permit.permit_id, "controlled failure") == first
                    else:
                        r.gate.settle(permit.permit_id, 1, Observation((100 + round_id,)))

    with ThreadPoolExecutor(4) as executor:
        futures = [executor.submit(control), *(executor.submit(execute, i) for i in range(3))]
        for future in futures:
            future.result(timeout=60)
    r.assert_invariants()
    r.close_pool("pool")
    r.cleanup("fake")
    snapshot = r.snapshot("pool")
    assert all(q.lifecycle is Lifecycle.TERMINAL for q in snapshot.queries.values())
    assert snapshot.in_flight == 0 and snapshot.invariant_total == 16000
    assert snapshot.consumed > 0
    r.release_pool("pool")
    assert not r._pools and not r._queries and not r._results
