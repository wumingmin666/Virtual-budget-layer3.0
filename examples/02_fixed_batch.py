"""同一 Runtime 连续处理两个独立的批次。"""

from vbl import VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_policies import run_fixed

requests = {"a": FakeRequest(length=3), "b": FakeRequest(length=10)}
with VBLRuntime(FakeBackend()) as runtime:
    for amounts in (None, {"a": 2, "b": 6}):
        batch = run_fixed(runtime, requests, total_budget=8, hard_cap=16, allocations=amounts)
        print(dict(batch.allocations), batch.snapshot.consumed, batch.snapshot.unallocated)
        assert batch.snapshot.consumed == (7 if amounts is None else 8)
