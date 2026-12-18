# 开发预算策略

新增算法请先读[算法开发与公平对比规范](algorithm-development.md)，核对允许的改动、实验条件和合入检查。

预算策略只读取同一观察边界上的输入，返回预算操作。Runner 管理计划 ID、版本和执行线程。八种内置方法通过 [build_factory](../../src/vbl_policies/registry.py) 选择，训练与实验命令见[实验指南](experiments.md)。

各方法的名称和交付状态见[方法目录](../policies/README.md)。现有 Fixed 的行为和可运行示例见 [Fixed](../policies/fixed.md)。批次级策略装配、预测器归属和多轮分配见[动态策略架构](../architecture/policies.md)与[单模型观测协议](../architecture/single-model-hidden-state.md#6-vbl-与-policy-的最小协议)。

## 从 Fixed 开始

`ReasoningWorkflow(..., reasoning_policy=...)` 可以直接接收 `Policy`。传 `FixedPolicy` 时显式配额以样本 ID 为键，Workflow 转成批内 Query ID。其他策略在 `context.query_data[qid]` 中可读取 `sample_id` 和 `prompt_tokens`，指令仍使用内部 `qid`。需要累计前缀时设置 `track_prefixes=True`。补答阶段独立使用 Fixed，推理阶段策略不能动用补答预留。同步工作流遇到 `WAITING_FOR_CONTROL` 会抛出 `NoProgress` 并清理池，需要外部干预时使用下方 Runner 接口。

```python
from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from vbl_policies import FixedPolicy

with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 8))
    for qid in ("a", "b"):
        rt.add_query(QuerySpec(qid, "p", 10), FakeRequest(6))
    with Runner(rt, "p", FixedPolicy({"a": 3, "b": 5})) as runner:
        print(runner.run().value)
        print(runner.history[0]["result"].status.value)
    assert rt.snapshot("p").consumed == 8
```

在注册完整个批次后启动 Fixed。无参数构造时按注册顺序均分池总额。显式配额必须与 ID 集合完全一致。账户的 `has_received_credit` 在获得 Grant 或转入额度后置为真。即使全部额度被回收且尚未消费，Fixed 也不会再次发放。

## 自定义 decide

下面的最小示例只向一条新请求发放一次额度，等候外部指令时返回空操作。

```python
from vbl import Grant, Lifecycle
from vbl.control import PolicyContext, PolicyDecision

class OfferOnce:
    def decide(self, context: PolicyContext) -> PolicyDecision:
        view = context.snapshot
        for qid, q in view.queries.items():
            if q.lifecycle is Lifecycle.OPEN and not q.has_received_credit:
                amount = min(q.hard_cap, view.unallocated, 4)
                if amount:
                    return PolicyDecision(
                        (Grant(qid, amount),),
                        diagnostics={"selected": qid},
                        expected_consumed={qid: q.consumed},
                    )
        return PolicyDecision()
```

| 观察字段 | 语义 |
|---|---|
| `snapshot` | 预算与请求状态的不可变副本 |
| `events` | 截至快照游标的增量，包括计划提交和终态。声明观测的策略在冲突重试时还会收到尚未处理成功的事件 |
| `prefixes` | 只有 track_prefixes=True 时累计，零输出可用 get(qid, ()) |
| `query_data` | 调用方给定的特征数据，正式比较禁止传入参考答案、评分与未来信息。建议仅使用普通标量和容器 |
| `last_result` | 最近一次非空计划的回执，第一次为 None |
| `features` | 声明模型观测后，仅本次决策可访问的批量副本。无读取需求时为 `None` |

## 读取模型状态

按需实现 `vbl.control.ObservingPolicy` 的 `observations(context)`。返回按顺序排列的 `FeatureRequest(qid, consumed)`，只声明本次确实需要的行。这个方法应当没有副作用。空元组允许策略沿用已有预测，也可在上一轮尚未结束时直接返回空决策。

Runner 在读取前后复核快照，调用 `decide` 后立即释放视图。提交时还会检查池代次、事件序号和所有开放请求的消费进度。不要将张量放入诊断或决策历史。事件重放可根据 `event.sequence` 去重。成功提交后可以在 `on_applied(plan, result)` 中固定配额。仅需初始特征的一次性方案可用 `DeferredFixed`。见[手动控制与工作流示例](backend.md#5-在同一请求上读取隐藏状态)。

## 执行节奏

`Runner(runtime, pool_id, policy, *, query_data=None, track_prefixes=False, every_tokens=1024, max_pending_events=16384, recorder=None, observe=None, on_diagnostics=None)` 在初始化、注册、控制提交、进入预算等待、终态、冲突或池累计新增指定 Token 数时决策。every_tokens=None 关闭周期触发。若长期没有决策，需要为待处理事件选择足够的上限。

可选的 `observe(events)` 同步接收本次读取的增量事件，也能收到 Runner 在结束时收集的终态事件。Workflow 用它统计实际授权与归还。`on_diagnostics(diagnostics)` 接收决策诊断，覆盖空决策和提交时发生冲突的提案。两种回调均应保持轻量。两者都不负责读取模型特征。

`step()` 至多推进一次，可能返回 PROGRESSED。`run(max_steps=100000)` 持续推进至以下状态之一。

- COMPLETE 表示所有 Query 都已终止。
- BUDGET_EXHAUSTED 表示池总额实际耗尽，Runner 结束剩余开放请求。总额恰好耗尽时优先返回此状态。
- WAITING_FOR_CONTROL 表示仍有开放请求但无法继续。外部授权或恢复后可以再次 run。

冲突后在下一步重新读取上下文并生成新计划，连续冲突 16 次或运行超过步数限制抛出 NoProgress。拒绝立即抛出 PlanRejected。不要在计划成功前更新不可逆的调度状态，使用 plan_applied 事件确认提交。Runner 仅关闭自己的订阅，外部 Recorder 和 Runtime 由调用方管理。

### 预测与调度粒度

| 方法 | 可调参数 |
|---|---|
| Fixed | 显式或均分配额 |
| RoundRobin、GreedyFinish | quantum、capacity |
| KnapsackFinish、GreedyGain | allocation_step |
| LiveFinish、LiveCorrect、LiveGain | allocation_step、quantum、capacity |

allocation_step 缺省取训练 interval，必须是其正整数倍且在预测覆盖内。GreedyGain 仍接受单独的旧 window 参数，禁止同时提供两个名称。Live 的 quantum 也须对齐 interval，允许小于候选步长。每轮按当前已提交位置重新取相对候选点，仅执行计划与时间片允许的额度。没有完整候选或正收益时停止，余量留池。GreedyFinish 使用初始曲线上的完整预测端点及独立的执行时间片。改训练网格需重新派生标签和训练权重。

## 在 Workflow 中切换方法


在仓库根目录执行 `PYTHONPATH=src .venv/bin/python examples/13_round_robin.py`。示例使用 Fake 后端，CPU 即可运行。两题共享 256 个推理 Token，第一题输出 50 后结束。Fixed 留下 78 个未分配 Token，RoundRobin 让第二题继续到 206。

Python 应用以批次工厂接入 [ReasoningWorkflow](task-workflow.md)。在已有的 Runtime、适配器、任务和输入上使用以下调用。

```python
from vbl_policies import build_factory
from vbl_workflows import AnswerBudget, ReasoningWorkflow

factory = build_factory("round_robin", quantum=16, capacity=32)
flow = ReasoningWorkflow(
    runtime, adapter, task,
    reasoning_policy_factory=factory,
    answer_budget=AnswerBudget.guaranteed(16),
    finalize_on_policy_finish=True,
)
result = flow.run(inputs, reasoning_budget=128 * len(inputs), reasoning_hard_cap=256)
print(result.reasoning.method_id, result.reasoning.diagnostics)
```

工厂为每批创建独立策略。直接操作 Runner 时仍可传入 `FixedPolicy`、`RoundRobinPolicy` 或自行实现的 `Policy`。使用 `reasoning_policy=` 时由调用者管理对象的生命周期，不同时传工厂。

方法的默认调度参数来自 `configs/policies/<method>.json`，可在实验的 `methods[].options` 中覆盖。学习型策略还要指定自己的 `predictor_version`。参见[方法目录](../policies/README.md)和[共享采集与训练](shared-trajectories.md)。
