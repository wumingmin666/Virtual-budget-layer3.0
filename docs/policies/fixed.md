# Fixed · 固定分配

| 项目 | 说明 |
|---|---|
| 实现状态 | v03 已实现，使用 `FixedPolicy` 和 `run_fixed` |
| 正式名称 | Fixed，方法标识 `fixed` |
| 决策时机 | 完整批次注册后，每条请求最多获得一次策略授权 |
| 预测器与训练 | 无。无需训练数据、权重或特征缓存 |

## 1. 适用场景

固定配额为每条请求设置预先确定的输出额度。适用于有明确单题费用限制的任务，也适合衡量动态分配能否让相同总预算答对更多题。提前完成的请求会归还余额，固定配额策略不把余额追加给其他题目。

## 2. 分配规则

批次含 `N` 条请求，总输出预算为 `B`。采用均分时，先令 `q, r = divmod(B, N)`。按注册顺序，前 `r` 条请求各获得 `q + 1`，其余各获得 `q`。显式配额模式下直接使用给定的逐题额度，允许配额之和小于总额。两种模式都要求每题额度不超过该题硬上限，超限时拒绝整批。

假设三道题按 A、B、C 顺序注册，总预算为 10，硬上限为 10。A 输出一个 Token 后结束，B 和 C 都需要超过三个 Token。

| 请求 | 初始配额 | 实际消耗 | 归还 | 结束原因 |
|---|---:|---:|---:|---|
| A | 4 | 1 | 3 | 自然 EOS |
| B | 3 | 3 | 0 | 固定配额耗尽 |
| C | 3 | 3 | 0 | 固定配额耗尽 |
| 合计 | 10 | 7 | 3 | 池内剩余 3 |

发放后，VBL 负责逐 Token 结算。策略通过账本字段 `has_received_credit` 识别已授权的请求。即使外部回收了该请求的全部额度，策略也不会再发放一次。

- **总额少于题数。** 按注册顺序，每题至多分到 1 个 Token。`run_fixed` 和 Workflow 会跳过零额度的推理提交，保留零消耗结果。
- **提前结束。** EOS 归还未消费的余额。触发硬上限、预算池耗尽时，运行记录保留实际终止原因。
- **补答。** `run_fixed` 只执行当前预算池。使用 `ReasoningWorkflow` 时，Workflow 检查推理答案并按独立补答预算选择候选。固定配额为零的题目仍可进入补答。已满足答案契约的输出会被直接采用。

## 3. 运行方式

使用 Python 3.10 及以上版本，在项目根目录以 `PYTHONPATH=src` 运行。此示例仅用 Fake 后端，无需 GPU 或模型文件。

```python
from vbl import Reason, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_policies import run_fixed

requests = {"A": FakeRequest(1), "B": FakeRequest(8), "C": FakeRequest(8)}
with VBLRuntime(FakeBackend()) as runtime:
    equal = run_fixed(runtime, requests, total_budget=10, hard_cap=10)
    assert equal.allocations == {"A": 4, "B": 3, "C": 3}
    assert equal.queries["A"].reason is Reason.EOS
    assert equal.queries["B"].reason is Reason.BUDGET
    assert equal.queries["C"].reason is Reason.BUDGET
    print(equal.snapshot.consumed, equal.snapshot.unallocated)

    explicit = run_fixed(
        runtime, requests, total_budget=10, hard_cap=10,
        allocations={"A": 0, "B": 2, "C": 5},
    )
    assert explicit.queries["A"].prefill_count == 0
    print(explicit.snapshot.consumed, explicit.snapshot.unallocated)
```

两行输出均为 `7 3`。第一批的 3 个 Token 来自 A 提前结束，第二批的 3 个 Token 从未分配。仅看池内余额无法区分这两种情况，需要结合初始配额和逐题实际消耗。

| 参数 | 约束与默认行为 |
|---|---|
| `total_budget` | `run_fixed` 必填，非负整数。表示本次运行的池总额 |
| `hard_cap` | `run_fixed` 必填，正整数。对每个请求生效 |
| `allocations` | 默认 `None`，按注册顺序均分。显式映射必须覆盖全部且仅覆盖本批请求，取值为非负整数 |
| `backend_id` | 默认 `"default"`，选择已注册的后端 |

在 `ReasoningWorkflow` 中通过 `reasoning_policy=FixedPolicy()` 选择均分，也可省略该参数。显式配额按样本 ID 指定。若设置了补答预算，`reasoning_budget` 只含推理额度，`total_budget` 包含两阶段总额，二选一。详见 [Task 与 Workflow 指南](../guides/task-workflow.md)。

## 4. 验证与结果

[策略实现](../../src/vbl_policies/fixed/policy.py)负责配额校验与授权，[批处理入口](../../src/vbl_policies/fixed/batch.py)负责注册、执行和释放。[单元测试](../../tests/policies/test_fixed.py)覆盖余数分配、零额度、提前结束、回收后不重发及错误清理。可在开发环境运行 `python -m pytest -q tests/policies/test_fixed.py`。
