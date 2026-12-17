"""额度用完后等待，发放新额度后从原请求继续。"""

from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as runtime:
    runtime.create_pool(PoolSpec("batch", 8))
    runtime.add_query(QuerySpec("q", "batch", 8), FakeRequest(length=5))
    runtime.apply("batch", Grant("q", 2))
    for _ in range(2):
        runtime.step()
    query = runtime.snapshot("batch").queries["q"]
    print(query.status, runtime.result("q").token_ids)
    assert query.status == "waiting_budget"
    identity = runtime.result("q").request_identity
    runtime.apply("batch", Grant("q", 4))
    for _ in range(3):
        runtime.step()
    result = runtime.result("q")
    print(result.reason, result.token_ids)
    assert result.request_identity == identity and result.prefill_count == 1
    assert runtime.snapshot("batch").unallocated == 3
