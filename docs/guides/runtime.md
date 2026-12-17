# VBL 使用指南

若要从数据文件直接获得答案、触发强制作答或评估准确率，请先读 [Task 与 Workflow 使用指南](task-workflow.md)。本页聚焦底层执行和手动控制。

## 1. 先在 CPU 上观察等待和续额

安装发行包后，下列代码可在任意目录运行。直接使用源码时设置 `PYTHONPATH=src`。

```python
from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 8))
    rt.add_query(QuerySpec("q", "p", 8), FakeRequest(length=5))

    rt.apply("p", Grant("q", 2))
    for _ in range(2):
        rt.step()
    assert rt.snapshot("p").queries["q"].status == "waiting_budget"
    original = rt.result("q").request_identity

    rt.apply("p", Grant("q", 4))
    for _ in range(3):
        rt.step()
    final = rt.result("q")
    assert final.token_ids == (100, 101, 102, 103, 104)
    assert final.prefill_count == 1 and final.request_identity == original
    assert rt.snapshot("p").unallocated == 3
    rt.close_pool("p")
    rt.release_pool("p")
```

Fake 的数字代表测试用 Token ID。第二次发放 4 个额度后只需生成 3 个 Token，剩下的 1 个在自然结束时归还池。等待期间多次调用 step 不会产生输出。真实后端等待时会继续占用 KV 容量。

## 2. Fixed 批量生成

```python
from vbl import VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_policies import run_fixed

requests = {"a": FakeRequest(3), "b": FakeRequest(10)}
with VBLRuntime(FakeBackend()) as rt:
    even = run_fixed(rt, requests, total_budget=8, hard_cap=16)
    fixed = run_fixed(rt, requests, total_budget=8, hard_cap=16,
                       allocations={"a": 2, "b": 6})
    assert even.snapshot.consumed == 7
    assert fixed.snapshot.consumed == 8
    print(fixed.queries["b"].reason)
```

- 均分按请求插入顺序分配余数。总额 10 分给三个请求得到 4、3、3。
- 显式映射必须覆盖全部请求，配额可以为零，总和允许小于池总额。每条配额必须满足硬上限。
- 早停额度回池，不进行二次分配。批处理对零配额直接归档，不提交后端。正配额请求必须能同时驻留。
- 每个调用创建独立池，退出时自动释放。返回值保留释放前的快照、配额、状态和完整结果。批次之间可以重用 ID。

## 3. 动态预算和取消

`rt.apply("p", Reclaim("a", 2), Grant("b", 2), Transfer("a", "b", 1))` 将三个操作放在同一事务中。只可回收或转移已发放且未预留的额度。暂停使用 `Hold`，恢复使用 `Resume`。要永久结束使用 `Finish` 或 `rt.cancel_query(qid)`。

控制线程调用取消后，执行线程仍需完成已经授权的计算。没有下一步生成时可以调用 `rt.cleanup()` 归档终态，获取结果后再关闭和释放池。完整操作见 [动态调整](../../examples/03_dynamic_budget.py) 和 [暂停恢复](../../examples/04_hold_resume.py)。

## 4. 进度读取和记录

高频计数使用 `rt.token_counts("p").counts`。需要新增 Token 时，在生成前创建 `sub = rt.subscribe("p")`，然后按当前计数或快照的序号读取 `sub.drain(until=boundary)`。详见 [增量示例](../../examples/05_incremental_observation.py)。

```python
from pathlib import Path
from vbl import VBLRuntime, PoolSpec, QuerySpec, Grant
from vbl.backends import FakeBackend, FakeRequest
from vbl.observation import JsonlRecorder

with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 3))
    rt.add_query(QuerySpec("a", "p", 3), FakeRequest(3))
    with JsonlRecorder(rt, "p", Path("events.jsonl")) as log:
        rt.apply("p", Grant("a", 3))
        for _ in range(3):
            rt.step()
            log.flush_boundary()
        rt.close_pool("p")
    rt.release_pool("p")
```

Recorder 以写模式打开目标文件，保留历史记录时请使用新路径。队列满时在步边界等待，磁盘失败会抛出 OSError。若观察游标落后触发 EventGap，应停止依赖该历史的决策。

## 5. 手动读取模型状态

读取账本用 `snapshot`，订阅执行事件用 `subscribe`，读取已提交前缀的隐藏状态用 `observe(pool_id, requests, expected_snapshot=...)`。最后一项要求后端声明相应能力。普通生成和事件记录无需开启模型观测。完整示例见[同一请求上读取隐藏状态](backend.md#5-在同一请求上读取隐藏状态)。

## 6. 真实模型

请先参考 [后端安装](backend.md)，再使用 [切换数据与模型](extension.md) 中的命令。注意 `hard_cap` 决定每条请求的物理上限及保守驻留预算。盲目提高该值可能导致容量不足。
