"""同一原子计划内，先回收再发放，并转移余额。"""

from vbl import Grant, PoolSpec, QuerySpec, Reclaim, Transfer, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as runtime:
    runtime.create_pool(PoolSpec("p", 10))
    for qid in ["a", "b"]:
        runtime.add_query(QuerySpec(qid, "p", 10), FakeRequest())
    runtime.apply("p", Grant("a", 8), Grant("b", 2))
    runtime.step()
    runtime.apply("p", Reclaim("a", 2), Grant("b", 2), Transfer("a", "b", 2))
    for _ in range(5):
        runtime.step()
    counts = runtime.token_counts("p")
    assert counts.counts == {"a": 4, "b": 6}
    print(dict(counts.counts))
