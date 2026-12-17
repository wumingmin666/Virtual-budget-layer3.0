"""使用同一事件边界上的计数和增量输出。"""

from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as runtime:
    runtime.create_pool(PoolSpec("p", 5))
    runtime.add_query(QuerySpec("q", "p", 5), FakeRequest())
    stream = runtime.subscribe("p")
    runtime.apply("p", Grant("q", 5))
    prefix = []
    for _ in range(5):
        runtime.step()
        counts = runtime.token_counts("p")
        for event in stream.drain(until=counts.event_sequence):
            if event.kind == "tokens_committed":
                prefix.extend(event.payload["token_ids"])
        assert len(prefix) == counts.counts["q"]
    stream.close()
    assert tuple(prefix) == runtime.result("q").token_ids
    print(prefix)
