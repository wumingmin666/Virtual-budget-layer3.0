# v0.3 公共 API 参考

## Runtime 与资源

从 `vbl` 导入 `VBLRuntime`、规格、命令、结果类型和枚举。后端从 `vbl.backends` 及相应子模块导入。默认后端 ID 为 `"default"`。

| 调用 | 行为与返回 |
|---|---|
| `VBLRuntime(backend=None)` | 可选注册默认后端。退出 with 时调用 shutdown |
| `register_backend(backend_id, adapter)` | 注册一次，通过能力检查后供一个或多个池使用 |
| `backend_capabilities(backend_id="default")` | 只读查询后端能力。工作流在建池前检查 `structured_outputs` |
| `create_pool(PoolSpec(pool_id, total_budget, backend_id="default", event_capacity=16384))` | 返回 PoolSnapshot。总额为非负整数，事件容量至少 8 |
| `add_query(QuerySpec(query_id, pool_id, hard_cap, on_exhaustion=Exhaustion.WAIT, metadata={}), backend_request)` | 注册后提交到引擎，返回 QuerySnapshot。硬上限为正整数，Query ID 在当前 Runtime 中唯一，释放后可重用 |
| `skip_query(spec)` | 零配额直接归档，未提交引擎，零 Prefill |
| `step(backend_id="default")` | 推进该后端所有关联池至多一步，返回发生输出或清理的 ID 集合。分块 Prefill 时可以没有输出 |
| `cancel_query(query_id)` | 禁止新许可并返回当前快照。在途请求仍需结算 |
| `observe(pool_id, requests, *, expected_snapshot=None)` | 返回 [FeatureBatch](../guides/backend.md#5-在同一请求上读取隐藏状态)。显式读取已提交前缀，不申请输出许可，使用 with 释放 |
| `close_pool(pool_id)` | 关闭新准入及新授权，返回快照。重复调用安全 |
| `cleanup(backend_id="default")` | 执行线程归档并释放终态引擎请求，返回已处理 ID |
| `release_pool(pool_id)` | 清理并删除已关闭、结清的池及其 ID、回执、结果索引 |
| `shutdown()` | 关闭池、清理并关闭引擎。多次调用安全。仍在内存中的归档结果可读到释放池为止 |
| `assert_invariants()` | 遍历所有池，核查预算与在途许可一致性，供测试使用 |

注册前的校验错误不会创建账户。后端提交失败会留下可审计的 ERROR 终态和空输出，调用者仍能关闭和释放该池。

## 观测与决策

`vbl.models.FeatureRequest(query_id, expected_consumed, feature=LAST_HIDDEN)` 指定池内唯一的读取目标。先检查 `runtime.backend_capabilities().model_features`。不支持时抛出 `CapabilityError`。非法边界抛出 `ValidationError`，快照在读取前后发生变化则抛出 `ConflictError`。调用者可以提供同池快照以检测同名池重建。

实现 `vbl.control.ObservingPolicy` 的策略用 `observations(context)` 声明有序目标，返回空元组时 `decide(context)` 收到的 `features` 为 `None`。视图仅在当次决策中有效。Runner 自动检查 `expected_generation`、`expected_event_sequence`、控制版本及开放请求的消费进度，连续 16 次冲突后抛出 `NoProgress`。成功提交后可通过 `on_applied(plan, result)` 确认提案。可选 `Runner(..., on_diagnostics=callback)` 在每次决策返回后接收诊断，包括空计划和提交冲突。`observe` 参数仍接收增量事件。

GreedyFinish、KnapsackFinish、GreedyGain 的 `build_factory` 接收 `checkpoint=Path(...)` 和 `model_sha256=...`。调用方从生成模型目录计算摘要。三个预测器的批量接口接收 BF16 隐藏状态矩阵和逐题上限。在线观测由 Runner 驱动，

`build_factory("live_correct", checkpoint=path, model_sha256=sha, quantum=16, capacity=8)` 创建[动态正确优先策略](../policies/live_correct.md#73-运行与接入)，依赖 vLLM V1 的当前前缀观测。`cache_predictions=False` 可以关闭策略的数值缓存。`live_finish` 默认容量仍为 32。两种策略均由 Runner 驱动，观测本身不消耗输出预算。

`vbl_policies.DeferredFixed(allocate)` 适用于注册后依赖初始状态的一次性分配。`allocate(context)` 返回以内部 Query ID 为键的完整整数映射，含零配额。Workflow 按批建立独立的决策器，计划成功后通过 `PreparedPolicy.committed_allocations()` 归档。详见[工作示例](../guides/backend.md#5-在同一请求上读取隐藏状态)。

## 控制事务

`apply(pool_id, *operations)` 使用当前控制版本提交，成功返回 PlanResult，拒绝时抛出 PlanRejected。支持 `Grant(qid, n)`、`Reclaim(qid, n)`、`Transfer(source, target, n)`、`Hold(qid)`、`Resume(qid)`、`Finish(qid, reason=Reason.POLICY)`。三种资金操作的 n 必须为正整数。

```python
from vbl import CommandPlan, Grant, PlanStatus

def grant_if_current(runtime, pool_id, qid, plan_id):
    view = runtime.snapshot(pool_id)
    plan = CommandPlan(plan_id, pool_id, view.control_version,
                       (Grant(qid, 2),), {qid: view.queries[qid].consumed},
                       expected_generation=view.generation,
                       expected_event_sequence=view.event_sequence)
    receipt = runtime.apply_plan(plan)
    return receipt.status == PlanStatus.APPLIED, receipt.reason
```

`apply_plan(plan)` 返回 `PlanResult(plan_id, status, control_version, event_sequence, reason)`。APPLIED 已提交，REJECTED 为非法操作，CONFLICT 为版本、代次、事件序号、消费前置条件或计划身份冲突。代次和事件序号是可选前置条件。仅重试同一个计划时复用 ID。

## 读取

| 接口 | 返回内容 |
|---|---|
| `snapshot(pool_id)` | PoolSnapshot 包含总额、消费量、在途量、未分配量、池代次 `generation`、控制版本、事件游标和只读 Query 映射 |
| `token_counts(pool_id)` | TokenCounts 包含已接受输出计数与游标，复杂度只随 Query 数量增长 |
| `subscribe(pool_id, after=None)` | 默认从当前边界开始。after=0 从池创建开始。订阅支持 drain(until)、wait(timeout)、close() |
| `result(query_id)` | GenerationResult 包含 token_ids、reason、prefill_count、recomputed_tokens、preemptions、request_identity 和 `feature_usage` |

QuerySnapshot 提供 `remaining`、`in_flight`、`consumed`、`hard_cap`、`lifecycle`、`blockers`、`terminal_reason`、`metadata`、`has_received_credit`，以及派生属性 `status`、`eligible`、`quiescent`。详细语义见[核心机制](../architecture/runtime.md)。

`Reason` 区分 EOS、HARD_CAP、BUDGET、POOL_BUDGET、CANCELLED、POLICY、ERROR、POOL_CLOSED。调用者应单独检查每个结果的 reason。批次结束状态无法替代单条结果的成功检查。

## 生成请求

`GenerationRequest` 输入为 `prompt: str` 或 `prompt_token_ids: tuple[int, ...]` 二选一。默认使用贪心采样，`temperature=0`、`top_p=1`、`seed=0`、`ignore_eos=False`。`output_constraint` 可选 `StructuredOutputConstraint(kind, value)`，支持的种类由后端能力声明。传入精确 IDs 时不重新编码。

`FakeRequest(length=32, token_ids=None, eos_token_id=None, fail_at=None, delay_seconds=0)` 提供可重复的测试轨迹。显式 token_ids 优先于 length，fail_at 是从零开始的模拟失败位置。

## 批量入口

`vbl_policies.run_fixed(runtime, requests, *, total_budget, hard_cap, allocations=None, backend_id="default")` 接受请求 ID 到请求对象的非空映射。`BatchResult` 提供只读 `queries`、`allocations`、释放前的 `snapshot` 和 `state`。低层 Runner 的使用见[策略指南](../guides/policy.md)。

固定分配使用 `run_fixed`、`FixedPolicy` 和方法 ID `fixed`。示例见 [Fixed](../policies/fixed.md)。

## 策略工厂

`vbl_policies.build_factory(method_id, *, checkpoint=None, **options)` 返回 `PolicyFactory`，可传给工作流。`fixed` 和 `round_robin` 免训练，其余六种方法的 `checkpoint` 指向各自版本的 `predictor.json` 文件。六种学习型方法直接装配时均须传入 `model_sha256=fingerprint(model_files(model_dir))`。六种方法线上都通过生成后端观测，不传 `encoder`。正式实验由装配层校验协议并传入方法需要的参数。详见[方法标识及各自参数](../policies/README.md)。

- 工厂可声明 `feature_requirement`，例如 `vbl.models.FeatureRequirement(("prompt_end", "committed_prefix"), width=predictor.width)`。Workflow 在正预算批次注册后、调度前检查 `runtime.backend_capabilities()`。`FeatureSpec` 表示后端提供的特征，`FeatureRequirement` 表示方法所需的特征。见[模型兼容性](../guides/model-compatibility.md)。
- `PolicyFactory.needs_prompt` 决定批次成员是否携带模型实际使用的 Prompt IDs。`prepare(batch)` 在提交本批请求前返回 `PreparedPolicy`。
- `PolicyBatch(members, budget, context_limit)` 传入按注册顺序的成员、推理池总额和上下文上限。`Member` 提供 `sample_id`、`query_id`、`hard_cap`、`prompt_ids`、`dataset_id` 和 `split`。
- `PreparedPolicy(policy, method_id, allocations=None, track_prefixes=False, ...)` 包含本批决策器与装配统计。若提供 `allocations`，须按内部 Query ID 覆盖整个批次。`None` 表示注册前没有预定配额。可能是逐轮调度，也可能通过 `DeferredFixed` 在注册后一次确定。`track_prefixes=True` 时由 Runner 随已提交的 Token 增量维护前缀。

## 数学与数值任务与数据

使用代码见 [Task 与 Workflow 指南](../guides/task-workflow.md) 与 [MATH-500 实验手册](../guides/math500.md)。下表中的类从对应包的顶层导入。

| 包 | 接口 | 返回或限制 |
|---|---|---|
| `vbl_datasets` | `GSM8KAdapter(path, *, dataset_id=None, split="test")` | 可迭代的 `Sample`，支持预处理和原始 GSM8K |
| `vbl_datasets` | `JsonlAdapter(path, *, dataset_id=None, split="test", id_field="id", input_fields=None, answer_field="solution", solution_field=None)` | 默认把 `problem` 映射到 `question`，用于 MATH-500 与自定义 JSONL。两个适配器均可调用 `iter_batches(batch_size)` 得到 `Batch.inputs` 和 `Batch.references` |
| `vbl_tasks` | `TaskInput(sample_id, inputs, dataset_id="local", split="test")` | 只读文本输入。`key` 是 `SampleKey(dataset_id, split, sample_id)` |
| `vbl_datasets` | `Reference(key, answer, solution=None)` | 单条参考值和可选解题文本。样本无标签时不提供 Reference |
| `vbl_tasks` | `NumericTask.boxed()`、`NumericTask.hash_numeric()`、`NumericTask.final_answer()` | `build_prompt(item)` 返回 `Prompt`。自定义时组合 `MathPromptBuilder`、`NumericAnswerContract` 和 `FinalizationSpec` |
| `vbl_tasks` | `MathTask.boxed()`、`MathAnswerContract` | 纯标准库数学表达式任务（协议 `math_boxed@1`），支持嵌套 `\boxed{...}` 提取与 LaTeX 规范化（`normalize_math_answer` / `canonical_math_text`），适用于 MATH-500 |
| `vbl_tasks` | `contract.resolve_reasoning(text)`、`contract.resolve_final(text)` | `AnswerResolution` 提供 valid、status、raw、extraction、canonical、rendered。数值契约限制数字字符串最多 1000 字符、十进制调整指数绝对值最多 1000 |

## 工作流

`vbl_workflows.ReasoningWorkflow(runtime, model_adapter, task, ...)` 接收外部管理的 Runtime。可选参数均为关键字。

| 参数 | 默认值和含义 |
|---|---|
| `reasoning_policy` | 两种策略参数均省略时使用 Fixed 均分。Fixed 显式配额使用样本 ID。传入已有策略实例时，调用者管理其跨批状态 |
| `reasoning_policy_factory` | 每批独立装配，与 `reasoning_policy` 互斥。示例见[操作指南](../guides/policy.md) |
| `answer_budget` | 默认 `AnswerBudget.none()`。也可用 `guaranteed(max_tokens=16)`、`best_effort(pool_budget, max_tokens=16)` |
| `finalization_mode` | `prompt_only` 或 `constrained`，默认前者 |
| `reasoning_sampling`、`answer_sampling` | 独立 `Sampling(temperature=0, top_p=1, seed=0, ignore_eos=False)` |
| `output_protocol` | 默认 `None` 表示普通文本。传 `OutputProtocol("<think>", "</think>")` 或 `OutputProtocol.from_config(model_config)` 启用相应模型的可见性规则 |
| `finalize_on_policy_finish` | 默认 False，控制策略主动结束且答案无效时是否补答 |
| `backend_id`、`event_dir`、`track_prefixes` | 默认 `"default"`、`None`、`False`。事件目录传入 Path，每个池独立记录 |
| `decisions_only` | 默认 `False`。指定 `event_dir` 后可设为 `True` 只持久化决策记录 |

`run(inputs, *, reasoning_hard_cap, total_budget=None, reasoning_budget=None)` 要求两种预算恰好指定一种。参数均按批次计算。`WorkflowResult` 提供 `plan`、`predictions`、`reasoning`、`answering`、`answer_allocations`、`summary`、`complete` 和 `total_output_tokens`。

同一流程可拆成 `plan_budget`、`run_reasoning`、`select_candidates`、`run_finalization` 和 `combine`。`StageResult` 包含精确输入输出 IDs、text、reason、allocation、hard_cap、prefill_count 等。分次授权的策略将 `allocation` 留空。`first_grant`、`grant_count`、`granted`、`recycled`、`waits` 提供实际授权和归还统计。方法标识与策略耗时见 `result.reasoning.method_id` 和 `result.reasoning.diagnostics`。没有创建补答池时 `result.answering.snapshot` 为空。

## 归档与评分

- `vbl_workflows.RunWriter(directory, metadata=...)` 在上下文内逐批 `append(result)`。使用新目录和一致的配置、数据版本与 split，退出时写入汇总。自定义 metadata 只放可序列化的非标签信息。
- `vbl_evaluation.Evaluator(scorer=None)` 默认使用 `NumericScorer(relative_tolerance=1e-4, absolute_tolerance=1e-8, strict=False)`。数学符号任务使用 `MathScorer(relative_tolerance=1e-4, absolute_tolerance=1e-8, timeout_seconds=5, float_rounding=6)`（两阶段等价判定：规范化精确匹配 + `math_verify` / `sympy` 符号等价校验），实验配置层通过 `build_scorer(config)` 按 `method`（`numeric_tolerance` 或 `math_equivalence`）统一分派。`evaluate(predictions, references, total_budget=...)` 可选传入总额计算利用率。`evaluate_run(directory, references)` 读取归档中的总额与预测。
- `EvaluationReport` 包含 `scores`、`accuracy`、`metrics`、`ratios`、`counts`、`extra_references`。`save(new_directory)` 保存逐条评分和汇总。缺标签与坏标签分别计数，零分母返回 `None`。

## 错误处理

`vbl.errors` 下的 VBLError 子类包括 ValidationError、ConflictError、PlanRejected、CapacityError、CapabilityError、EventGap、NoProgress。模型请求构造和游标范围错误使用 ValueError。后端运行异常保留原始异常，调用方应使用上下文管理器确保清理。
