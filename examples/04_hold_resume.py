"""Hold 期间可以调整余额，但不能产生新输出。"""

from vbl import Grant, Hold, PoolSpec, QuerySpec, Resume, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as runtime:
    runtime.create_pool(PoolSpec("p", 5))
    runtime.add_query(QuerySpec("q", "p", 5), FakeRequest())
    runtime.apply("p", Grant("q", 2))
    runtime.step()
    runtime.apply("p", Hold("q"), Grant("q", 3))
    runtime.step()
    print(runtime.snapshot("p").queries["q"].status)
    assert runtime.token_counts("p").counts["q"] == 1
    runtime.apply("p", Resume("q"))
    runtime.step()
    print(runtime.result("q").token_ids)
    assert runtime.token_counts("p").counts["q"] == 2
