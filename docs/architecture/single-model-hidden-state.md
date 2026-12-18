# 单模型 Hidden State 提取与在线预算控制


[现有预算语义](runtime.md) · [策略架构](policies.md) · [LiveFinish 预测目标](../policies/live_finish.md)

## 1. 设计决策与范围

**同一个 vLLM 请求负责生成和观测。** 基础模型读完已知前缀后，可以先保留末位向量和原请求的 KV，等 Policy 发放额度再做词表投影与采样。每个请求最多保留一个等待采样的向量。预测只读它的副本。生成不依赖 Predictor 的预测值恢复采样。

本设计解决三个具体问题。

| 边界 | 决策需要 | 方案 D |
|---|---|---|
| 尚未授权 | 所有候选的初始 `h₀` | 显式执行无采样 Prefill，完整读完 Prompt 才发布 |
| 刚提交第 16 个 Token | 已读入第 16 个 Token 的 `h₁₆` | 只读入刚提交的 `y₁₆`，停在词表投影之前 |
| 重新授权 | 从同一请求生成 `y₁₇` | 先取得 Permit，再使用 `h₁₆` 采样一次，之后恢复普通 Decode |

**首版验证范围**为本项目固定的 vLLM 0.31.0 补丁、V1 GPUModelRunner、Qwen2.5-1.5B-Instruct、BF16、单卡单进程、同步 eager、单组全注意力 KV、`n=1`，关闭前缀缓存、投机解码和异步调度。观测首批支持普通文本推理、贪心与按请求设种子的温度及 top-p 采样。强制作答仍由独立 Query 走现有受约束生成流程。分布式执行、混合模式批次、任意中间层、训练轨迹导出和其他后端的原生观测留待单独评估。

**当前能力判定**见[模型兼容性与验收](../guides/model-compatibility.md)。模型类型和示例维度不作为准入条件。配置只提供候选宽度，引擎启动后依据实际 Worker 判定能否观测和恢复采样。接入新架构仍需独立验证末位向量语义。

这里的单模型指**线上同一生成引擎只有一份基础权重，每个请求只有一份生成 KV**。策略各自拥有预测头、训练集派生物和预测缓存。离线提取训练特征仍可在独立进程使用 Transformers。方案 D 不改变训练目标，也不保证原有权重无需校准。

## 2. 现状与改动边界

原有生成路径有四处限制。单纯在模型末层挂 Hook 无法覆盖完整流程。

1. [Runtime.step](../../src/vbl/runtime.py) 根据生成资格驱动后端。[SchedulerHooks](../../src/vbl/backends/vllm_hooks.py) 在请求到达可能输出的位置时申请 Permit。初始未授权请求需要独立的观测入口，普通 `step()` 的零额度语义保持不变。
2. 在当前非投机路径中，GPUModelRunner 取 `hidden_states[logits_indices]` 后执行 `compute_logits`。分块 Prefill 的中间块也有末位行。当前某些路径会采样后丢弃结果，不能把这个行为用于无授权观测。
3. 在完整读完前缀后，Scheduler 正常计算的待输入数量为 0。其输出更新循环又要求 `num_tokens_scheduled > 0`。恢复采样需要独立工作项和收尾路径。虚报一个输入会重复写 KV，填零会违反现有调度假设。
4. [Workflow](../../src/vbl_workflows/workflow.py) 在创建池、注册请求之前调用 `factory.prepare`。三个初始预测方法在这里校验覆盖范围和批次约束，注册后的第一次决策才向后端申请初始状态。

完整改动以 [vLLM 固定补丁](../../adapters/vllm/vllm-0.31.0.patch) 为源。下文提及的 vLLM 内部路径均相对于补丁所对应发行版的 `vllm/`，不依赖某台机器的 `.deps` 目录。

## 3. 状态定义与预算不变量

### 3.1 什么是当前状态

设实际输入 Token IDs 为 $X$，长度为 $P$。已提交的推理序列为 $y_1,\ldots,y_a$，其中 $a$ 等于 VBL 的 `consumed`，含已接受的 EOS。定义

$$
h_a=\operatorname{Backbone}(X,y_1,\ldots,y_a)[P+a-1].
$$

索引从 0 开始，位置取最后有效 Token，特征取最终归一化后、LM Head 前。首版语义版本沿用 `post_norm_last_valid_bf16_v1`。对本地 Qwen 模型，单行是 1,536 维 BF16。若实际模板、分词器、模型、特征位置或精度不匹配，加载或观测时应拒绝使用。

设 $L=P+a$ 为已知序列长度，$C$ 为后端**已经确认完成**的 Backbone 输入长度。vLLM 会在派发时预先推进 `num_computed_tokens`，因此必须等 Worker 完成、Scheduler 对账、请求仍有效后再发布状态。单看计数相等无法证明向量可用。

| 稳定边界 | 已提交 $a$ | 已确认 $C$ | 是否有可恢复向量 |
|---|---:|---:|---|
| 初始注册 | 0 | 0 | 否 |
| 部分 Prompt 已计算 | 0 | $0<C<P$ | 否 |
| 初始观测完成 | 0 | $P$ | $h_0$ |
| 已从 $h_{15}$ 采样并提交 $y_{16}$ | 16 | $P+15$ | 否 |
| 边界观测完成 | 16 | $P+16$ | $h_{16}$ |
| 从 $h_{16}$ 恢复采样并提交 $y_{17}$ | 17 | $P+16$ | 否 |

最后两行说明为何第 17 个 Token 的采样不需要新的 Backbone 输入，接下来普通 Decode 正好有一个尚未读入的 $y_{17}$。表中假设请求未终止。已终止请求无需再构造下一决策状态。

### 3.2 账本只按已接受的输出计费

沿用[现有核心约束](runtime.md)。这里的 `in_flight` 表示输出 Permit，不等于 vLLM 内部尚未完成的输入计算量。

```text
total_budget = unallocated + Σ(remaining + in_flight + consumed)
remaining + in_flight + consumed ≤ hard_cap
0 ≤ in_flight ≤ 1
```

- `Grant` 转移额度，真实输出必须先 `reserve`，接受后按真实 Token ID `settle`。确认未接受输出才可以 `refund`。
- `OBSERVE` 只读已知输入并更新后端计算状态，不申请或结算生成 Permit，不推进采样 RNG，没有输出事件，也不更改账本和控制版本。独立记录耗时和计算量。
- `unallocated=0` 可能意味着额度已经发完但尚未消费。整池耗尽沿用 `snapshot.exhausted`，不能因此跳过剩余授权或在途结算。

以总额 128、单题每次发放 16 为例。表内不含补答池。

| 操作后 | 已消费 | 账户余额 | 在途 | 未分配 | 可用状态 |
|---|---:|---:|---:|---:|---|
| 注册并完成初始观测 | 0 | 0 | 0 | 128 | $h_0$ |
| 第一次 Grant | 0 | 16 | 0 | 112 | $h_0$ |
| 首次采样取得 Permit | 0 | 15 | 1 | 112 | $h_0$ 被本次采样占用 |
| 提交第 16 个 Token | 16 | 0 | 0 | 112 | 无 |
| 读入第 16 个 Token、预测、等待 | 16 | 0 | 0 | 112 | $h_{16}$ |
| 第二次 Grant | 16 | 16 | 0 | 96 | $h_{16}$ |
| 恢复采样取得 Permit | 16 | 15 | 1 | 96 | $h_{16}$ 被本次采样占用 |
| 提交第 17 个 Token | 17 | 15 | 0 | 96 | 无 |

## 4. 执行模式与请求状态机

### 4.1 三条路径

| 模式 | 本轮读取的输入 | KV | LM Head 与采样 | Permit |
|---|---|---|---|---|
| `GENERATE` | 常规 Prefill 或 Decode 的待处理位置 | 按原路径更新 | 保持现有普通生成语义 | 可能产生已接受输出前按原 Gate 申请 |
| `OBSERVE` | 从 $C$ 到 $L$ 的缺失位置，区间左闭右开 | 只写缺失位置 | 全部跳过，包括中间块 | 无，必须有明确观测请求 |
| `SAMPLE_ONLY` | 已缓存的 $h_a$，无新 Token 输入 | 保持不动 | 复用 vLLM 投影与采样，至多一个输出 | 必须先取得 |

以下状态只存在于后端，Query 仍沿用 `OPEN / CLOSING / TERMINAL`。

```mermaid
stateDiagram-v2
    [*] --> NeedsForward: 注册
    NeedsForward --> NeedsForward: 部分 Prefill 或常规生成仍未结束
    NeedsForward --> Ready: OBSERVE 完成并通过校验
    Ready --> Ready: 等待、重复读取或未取得 Permit
    Ready --> Sampling: 取得 Permit 并锁定向量
    Sampling --> NeedsForward: 接受一个 Token 并使旧向量失效
    Sampling --> Ready: 确认未执行采样且已退回 Permit
    NeedsForward --> Released: 终止并清理
    Ready --> Released: 终止并清理
    Sampling --> Released: 在途结算后终止
    Released --> [*]
```

每个请求在同一次引擎调用中只能进入一种模式。首版按模式分批执行。显式观测调用只推进白名单内请求。正常生成推进时，在已授权的 `Ready` 请求和普通可运行请求之间轮转非空批次，避免反复恢复少量请求使其他请求长期等待。未授权的 `Ready` 请求不阻塞已有授权的请求。

### 4.2 时序

```mermaid
sequenceDiagram
    participant R as Runner
    participant P as Policy 和 Predictor
    participant B as VBL Runtime 与 Gate
    participant E as vLLM 后端
    R->>P: 询问当前快照需要哪些特征
    P-->>R: qid 与 expected_consumed=0
    R->>B: 请求观测
    B->>E: OBSERVE 初始 Prefill
    E-->>B: 已确认的 h0
    B-->>R: 临时特征副本
    R->>P: 基于有效快照决策
    P-->>R: Grant 16
    R->>B: 提交计划并推进生成
    E->>B: 申请首个 Permit
    B-->>E: Permit
    E->>B: SAMPLE_ONLY 提交 y1
    Note over B,E: y2 至 y16 沿用普通生成和逐 Token 许可
    R->>B: 在已提交 16 时请求观测
    B->>E: OBSERVE 仅读入 y16
    E-->>B: 已确认的 h16
    B-->>R: 临时特征副本
    R->>P: 根据新状态和真实余额重规划
    alt 重新获得授权
        R->>B: 提交新 Grant
        E->>B: 申请新 Permit
        B-->>E: Permit
        E->>B: SAMPLE_ONLY 提交 y17
    else 暂时未选中
        Note over B,E: 保留 KV 和 h16，不采样
    end
```

图中省略了调度、引擎调用和各次许可的回执。任何一次 Grant 均须等计划成功提交后才生效。

## 5. 定制 vLLM 的实现边界

### 5.1 观测路径

通过 `SchedulerOutput.vbl_observe` 与 `vbl_samples` 区分模式。Worker 以内部请求 ID 为键，返回 `VBLBoundary(start, end, vector)`。区间左闭右开。中间块的 `vector` 为空。单进程内由 [Boundaries](../../src/vbl/backends/vllm_features.py) 持有 Worker 创建的独立 GPU 张量，Scheduler 确认后才能交给观测者。观测者拿到 `stack` 产生的副本。恢复时按 Worker 当前行序重新组批，在标准 `sample_tokens` 路径完成采样和输出更新。


1. [VLLMBackend](../../src/vbl/backends/vllm.py) 把外部 Query ID 映射到当前内部请求与注册代次。Scheduler 对等待队列和运行队列都识别显式观测目标。只允许补齐已经存在的 Token IDs，不能申请一个虚拟 Grant 来触发 Prefill。
2. 复用已有 admission、KV Block 分配、位置编码和分块限制。每块按实际输入数更新 vLLM 内部计算在途计数。块完成后对账，未到目标时继续读取。异常或无进展时退出并清理，不能伪造完成通知。
3. 在 `v1/worker/gpu_model_runner.py` 的 `compute_logits` 前，用**当次实际请求排列**和各行有效末位取向量。检查位置及身份。中间块不发布，最终块只复制目标行。所有观测块都绕过 sampler，不能依赖 `discard_request_mask` 在采样后丢弃。
4. `v1/engine/core.py` 的普通路径在 `execute_model` 返回 `None` 时继续调用 `sample_tokens`。观测使用显式完成结果，包含请求 ID、输入范围、完成标记及状态引用。不要遗留普通 `ExecuteModelState`。Scheduler 单独处理观测回执，更新已确认计算长度，清理计算在途项，处理已取消请求，禁止将回执送入文本输出处理。
5. 仅当 $C=L$、输入与请求代次仍匹配、请求尚可观测时发布 `Ready`。如果已计算完成却缺少有效向量，判为后端状态错误，不能偷偷回退一个位置重算。

### 5.2 恢复采样路径

`SAMPLE_ONLY` 使用单独的待采样请求列表，**不写入普通 `num_scheduled_tokens` 映射**。它必须能在普通输入调度数为零时被 EngineCore 识别为有效工作。仅添加一个标志而保留普通路径的空批次早退，会使已授权请求卡住。

| 位置 | 需要完成的工作 |
|---|---|
| `v1/core/sched/scheduler.py`、调度输出 | 选择已授权且有同前缀向量的请求。先经 Gate 申请单 Token Permit。申请失败的行不得进入投影或采样。等待中的其他向量继续驻留 |
| EngineCore、Executor、Worker | 通过显式恢复入口将请求列表交给实际持有模型的 Worker。无新输入、无虚构位置、无额外 KV 分配。恢复结果仍走正常请求输出链路 |
| GPUModelRunner | 按实际被授权的请求重建采样批次。恢复临时离开输入批次的请求，核对行映射、历史、每请求 RNG、采样参数和处理器。用持久向量计算 logits，复用同一采样器及单次 Worker 记账 |
| Scheduler 收尾与 [Hooks](../../src/vbl/backends/vllm_hooks.py) | 复用标准输出校验、停止判断、请求更新和输出发布。对每个 Permit 恰好结算一次。普通计算的在途计数和已计算长度不因这次采样增减 |

Worker 输出历史、InputBatch 的下一输入位置、Scheduler 的已知序列和 VBL 接受的 Token 必须一一对应。一次有效提交使 $a$ 与 $L$ 各加一，$C$ 不变，原向量失效。不得重复追加 Worker 已写入的 Token。恢复路径沿用原请求的生成上限与 EOS 处理，不能通过重新注册请求恢复。

### 5.3 所有权与失效

- 后端以 `(backend实例, pool, query_id, 注册代次, 内部request_id, a, 特征版本)` 绑定向量。批内行号只用于本次拷贝。缓存保存独立、连续的末位张量，避免切片引用完整的模型输出、临时批次或 Logits。
- 生成端独占待采样向量。Policy 取得本次决策的隔离副本，首选同设备批量运行小型预测头，只把规划所需的概率送回 CPU。禁止把恢复向量本体暴露给用户计算。复制、推断和释放遵循同一 CUDA 流或显式事件依赖。
- 同前缀重复观测直接返回副本。Grant、Reclaim、Hold 和 Resume 不改变已提交前缀。Hold 期间保留已有状态，暂停新的计算。已观察的请求即使本轮没被选中也保留 KV 与向量。
- 每个请求只保留最新一个可采样向量。32 个请求、1,536 维 BF16 的向量净存储为 96 KiB，另计隔离副本、预测头、KV、采样工作区与框架分配。该数值不代表整机峰值显存。
- 核对通过前，观测结果不得被采样使用。已取得 Permit 的状态只能被本次采样占用。已执行采样却无法证明结果和 RNG 一致时，终止故障请求并清理，不把它退回可重试状态。

## 6. VBL 与 Policy 的最小协议

下表给出当前协议。特征类型定义在 [models/features.py](../../src/vbl/models/features.py)，观测功能由后端按能力提供。

| 层与入口 | 输入、输出及约束 |
|---|---|
| [BackendCapabilities](../../src/vbl/backends/base.py) | 可选 `model_features`，默认空。声明特征名、语义版本、精度、宽度和适用执行范围。能产生特征的实际 Worker 必须与能力声明匹配 |
| `Policy.observations(context)` | 可选的无副作用查询。返回当前池所需的 `(query_id, expected_consumed, feature)` 有序集合。普通 Policy 无需实现 |
| [Runtime](../../src/vbl/runtime.py) 的 `observe` | 绑定池、快照和观测目标，校验模型能力、身份、阶段与长度。在同一后端执行锁内调用 `backend.observe`，账本锁只用于短暂检查 |
| `FeatureBatch` 与 [PolicyContext](../../src/vbl/control/policy.py) | 附加可选、短生命周期的 `features` 视图，包含行键、已确认位置与数据访问器。核心协议不导入 PyTorch。视图不进入持久快照、计划、事件或 JSON |
| [Runner](../../src/vbl/control/runner.py) | 收集事件、组织观测、校验快照、调用原有 `decide(context)`、提交计划、释放视图。原有 `Runner.observe` 为事件回调，保持独立 |
| Policy 私有 Session | 缓存预测曲线，决定何时复用或裁剪，与采样所需向量分开管理。只允许缓存当前批次的状态 |

### 6.1 一次决策如何保持一致

1. 按 `snapshot.event_sequence` 收齐事件。仅满足当前策略的决策条件时申请观测。LiveFinish 采用同步轮次，所有请求均无 `remaining` 和 `in_flight`，且存在可行候选时才读取变化的前缀。
2. 后端执行锁内先检查请求已注册、同池、开放、无在途、未被 Hold、未到硬上限，`consumed` 和已接受输出长度匹配。只允许观测绕过等待额度的阻塞。拒绝越界、未来位置、跨池、重复或失效的注册 ID。观测期间不能顺带生成其他池的输出。
3. 完成后重新读取池快照。若 `control_version`、候选集合、生命周期、余额或所依赖的消费进度发生变化，丢弃本次决策视图，收齐增量事件后重试。已经确认且身份与前缀仍有效的后端向量可复用。重试不能吞掉事件或重复执行已提交 Grant。
4. 决策给出的 `CommandPlan` 使用新快照的版本、池代次和事件序号，并在 `expected_consumed` 中覆盖所有影响选择的请求，包括沿用预测缓存的候选。普通结算可能只改变事件序号，因此只检查控制版本不够。冲突重试沿用现有上限和新计划 ID，成功提交后才确认分配结果。
5. 观测完成本身不改变 VBL 消费计数。Runner 在同一次决策内继续规划，避免等待一个永远不会产生的输出事件。无可行操作时沿用已有手动等待或同步 Workflow 退场规则，不通过重复观测制造进展。

### 6.2 停止、取消与异常

| 场景 | 行为 |
|---|---|
| 同一请求暂停多轮，未生成新 Token | 复用预测曲线和当前待采样向量。余额变化只影响可行范围 |
| 请求已 EOS、达到上限、池已耗尽或确定没有可行端点 | 不再为该次决策发起观测。沿用现有终止和补答规则 |
| 观测中取消、关闭、过期或发生冲突 | 不发布过期视图。先确认 Worker 收尾，再释放终态请求状态。观测本身没有 Permit 可退 |
| 采样许可被拒绝 | 不执行采样。若请求仍有效，保留当前向量 |
| Permit 已取得时发生取消 | 不撤销在途许可。确认接受的输出照常收费，只有确认未接受时才退回。确认 EOS 仍按现有优先级处理 |
| Worker 故障或请求映射不一致 | 停止发布结果，核清已有 Permit，记录失败并清理。若无法证明引擎内部一致，则隔离并重建引擎，禁止盲目重试采样 |
| 池释放、请求取消或结束 | 释放 KV、后端特征、临时副本、映射和策略缓存。重复清理应安全，下一批不能命中上一批的状态 |

## 7. 方法接入与兼容

| 方法 | 需要的观测 | 策略行为 |
|---|---|---|
| Fixed、RoundRobin | 无 | 保留现有调度。Fixed 已知零配额继续 `skip_query`，无 Prefill |
| GreedyFinish | 仅初始态 | 缓存初始完成分布，以后只按存活条件续额 |
| KnapsackFinish、GreedyGain | 仅初始态 | 注册后一次得到完整配额。提前结束余额不再分配 |
| LiveFinish | 初始态和已变化的决策边界 | 从当前向量直接预测剩余完成分布，每轮动态规划 |
| [LiveCorrect](../policies/live_correct.md) | 初始态和已变化的决策边界 | 预测 EOS、合规和条件正确率，以自然正确完成概率求解背包，K=8、Q=16 |
| [LiveGain](../policies/live_gain.md) | 初始态和已变化的决策边界 | 预测 17 个相对端点的最终正确率，以净收益求解背包，K=8、Q=16 |

[PreparedPolicy](../../src/vbl_policies/preparation.py) 继续表示批次策略。工厂装配时验证配置与协议，`prepare` 检查上限与首窗可行性。请求全部注册后，首轮决策才可读取模型状态。一次性方法的配额在计划被接受后固定，由 `DeferredFixed` 把经校验的完整配额映射交还 [StageExecutor](../../src/vbl_workflows/execution.py) 归档，避免延后决策导致 `StageResult.allocation` 丢失或重复授权。

对需要观测的请求，最终零推理也可能已有一次 Prefill。一次性配额为零时明确结束该请求。三种 Live 方法在仍有其他授权时，本题当轮规划为零表示等待。整池一开始就无生成预算时直接沿用既有预算结束流程。观测能力不要求修改补答池、Answer Contract 或评分。

### 初始预测的接入

[初始观测辅助函数](../../src/vbl_policies/common/initial.py)校验注册顺序、已提交长度 0、实际输入末位、BF16 与向量宽度。三个方法分别加载各自的 CPU 预测头，将一次整批的隔离向量移到 CPU 计算。GreedyFinish 会话保存初始分布，后续只用账本与事件更新优先级。KnapsackFinish 与 GreedyGain 在首个成功计划内确定配额。观测耗时、预测耗时和求解耗时单列。离线训练时，三种初始方法和三种 Live 方法使用[同一离线提取函数](../../src/vbl_policies/common/hidden.py)，在各自的准备流程中选取不同位置。运行路径不导入该模块。

### LiveFinish 接入示例

首版预测窗口 16，时间片 16，容量 32。各候选以当前状态预测的 $F_{i,a_i}(h)$ 作为多选背包价值。追加长度 $h$ 取不超过单题余量及未分配余额的完整窗口，包含 0。每轮只发放最多一个时间片。无正价值可行选项时区分无收益与不足一窗。调度规则属于 [LiveFinish](../policies/live_finish.md)，后端不能假设一定在 16 的倍数观测。

例如总额 64，A、B、C 三题都先获得 $h_0$。第一次只给 A、B 各 16。A 在第 10 个 Token 自然结束，B 用满，C 等待。下一轮余额为 $64-10-16=38$。此时 A 释放，只对 B 读入 $y_{16}$，C 复用初始结果。若本轮选中 C，C 从 $h_0$ 直接采样首个 Token，B 的 $h_{16}$ 保留到后续授权或终止。

### LiveCorrect 和 LiveGain 接入

[滚动调度](../../src/vbl_policies/common/rolling.py)为三种在线方法分别建立独立会话。LiveCorrect 的 33 个输出包含每窗 EOS 风险、EOS 条件下的合规率以及一项跨窗共享的条件正确率。只有当前状态变化才刷新相应预测，数值分量可从决策归档复算。LiveGain 使用同一观测协议，由自身将端点正确率转成可正可负的收益。

## 8. 验证与成本边界

线上观察向量按相同 Token IDs、相同位置与离线 Transformers 的最终层特征对比。对照进程分开运行。校验精确索引、向量误差、预测曲线和实际决策差异。跨引擎数值允许受 BF16 和批次影响，不能仅靠相似度判断位置。

每批单列初始 Prefill、边界输入、缓存命中、未用于后续采样的观测、恢复采样次数、预测和求解时间、峰值显存及端到端吞吐。实际模型输入开销与推理、补答两个输出池的消费分开报告。已复用于下一次采样的边界计算不能同时算作普通 Decode 和额外重算。

单份权重和可复用的边界向量是设计目标。最终未获授权的请求仍可能消耗了 Prefill 或末位前向，分批执行也可能增加延迟。
