# 核心机制与并发语义

## 一笔预算如何流动

Pool 有固定总额 `total_budget`。Query 有物理上限 `hard_cap` 和三个计数。`remaining` 可以被收回，`in_flight` 已经获准生成，`consumed` 已经接受并计费。

```text
total_budget = unallocated + Σ(remaining + in_flight + consumed)
remaining + in_flight + consumed ≤ hard_cap
0 ≤ in_flight ≤ 1
```

所有计数均为非负整数。Ledger 维护池级计数和账户，交易仅复制涉及的账户。每次变更检查计数，本地测试还用 `assert_invariants()` 对全部账户求和并核对未结清 Permit 数量。

| 操作 | 未分配 | A 余额 | A 在途 | A 已消费 | B 余额 |
|---|---:|---:|---:|---:|---:|
| 创建总额 10 | 10 | 0 | 0 | 0 | 0 |
| Grant(A, 4) | 6 | 4 | 0 | 0 | 0 |
| reserve(A) | 6 | 3 | 1 | 0 | 0 |
| settle 接受一个输出 | 6 | 3 | 0 | 1 | 0 |
| Transfer(A, B, 2) | 6 | 1 | 0 | 1 | 2 |
| A 主动结束 | 7 | 0 | 0 | 1 | 2 |

## 事务与版本

`CommandPlan` 包含唯一计划 ID、池 ID、期望控制版本、按序操作、可选消费计数条件。只要某一步资金不足、目标已终止或越过上限，整笔交易就会被拒绝。可以先回收再发放。同一笔交易中希望立即复用某个即将 Finish 的账户余额时，先显式 Reclaim，自动回收发生在提交阶段。

注册、控制提交和结束会改变 `control_version`。普通预留和结算只推进 `event_sequence`，避免每个 Token 都让控制计划过期。依赖特定前缀时传 `expected_consumed`。并发下取同一个快照的两个计划按获得池锁的顺序提交，后者会看到版本冲突。

同一池内，同 ID 同内容的计划返回第一次的回执，包括拒绝和冲突。换内容复用 ID 得到 CONFLICT。重新决策必须用新 ID。结算重试也要求内容相同。计划和结算回执保留至释放池，空间随交易和许可数量增长。

## 执行生命周期

```mermaid
stateDiagram-v2
    [*] --> OPEN
    OPEN --> CLOSING: Finish / Cancel / close_pool
    OPEN --> TERMINAL: EOS 或硬上限结算
    CLOSING --> TERMINAL: 在途为零并回收余额
    TERMINAL --> [*]: 释放池
```

| 观察状态 | 含义 |
|---|---|
| ready | 仍开放，有余额，未暂停，无在途 |
| running | 有在途且仍有余额 |
| budget_draining | 最后一个额度正在结算 |
| waiting_budget | 无余额，无在途，可以再次发放 |
| held | 策略暂停，仍需看 `quiescent` 判断是否完全停稳 |
| closing | 禁止新授权，等待在途结清 |
| terminal | 已结清，无法复活 |

阻塞原因可以同时包含 BUDGET 和 POLICY_HOLD。Hold 保留余额，Grant 保留 Hold，Resume 不补充余额。`Exhaustion.WAIT` 默认等待。`FINISH` 在下一次推进或申请许可时遇到无余额、无在途且未暂停的 Query，会按预算结束。注册后应在首次推进前发放初始配额。

Gate 的 `is_eligible` 只做调度提示。可能产生输出的执行必须在调用模型前成功 `reserve`。一次 Permit 接受 0 或 1 个 Token，提交时必须给出准确 ID。已确认没有接受输出时可以 refund。取消和关闭不能撤回在途 Permit，后端仍需对已接受的 Token 收费。确认的 EOS 优先于同一边界的截断或取消。Prefill 不计输出预算。

## 显式观测与输出授权

`step()` 只推动具备输出资格的请求。零授权的显式 `observe()` 可以读 Prompt 或补齐尚未读入的已提交 Token，不改变消费、在途许可、余额和事件序号。观测不能绕过 Hold、终态、消费进度或同池检查。后端在恢复采样前申请真实 Permit，复用已计算的状态。详见[位置、缓存与生命周期](single-model-hidden-state.md)。

## 锁与观测

每个池有一把可重入锁。后端实例的执行、显式观测、提交、归档、释放串行化。观测时比较同一池的前后快照。`PoolSnapshot.generation` 区分同名池的不同实例。不同线程可以同时读快照、控制计划和取消请求。应用应让一个执行线程驱动同一后端。后端调用、策略计算和日志写入都在账本锁外进行。

事件按池严格递增。预留和结算事件已经包含普通在途变化，只有阻塞、终止等边界另发执行状态事件。`snapshot.event_sequence` 和 `token_counts().event_sequence` 可作为 `drain(until=...)` 的上界。增量日志默认保留 16384 条，过期游标抛出 EventGap。日志不能用于崩溃恢复。

## 源码定位

- `core/ledger.py` 持有账户和池级计数，完成终止回收与事件发布。
- `core/lifecycle.py` 计算账户执行资格和可观察状态。
- `core/transaction.py` 验证操作、提交增量、保留计划回执。
- `core/gate.py` 执行预留、退款和结算。Permit ID 包含池标识与实例随机命名空间，重建同名池不能沿用旧许可。
- `models/features.py` 定义特征协议，`backends/vllm_features.py` 管理请求边界与隔离副本。
- `runtime.py` 管理注册与后端串行调用，按待清理的终态 ID 归档结果。
