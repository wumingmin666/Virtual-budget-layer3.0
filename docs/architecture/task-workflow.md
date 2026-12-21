# Task 与 Workflow 架构设计

**数值问答与数学符号解答均已实现。** [使用指南](../guides/task-workflow.md)与 [MATH-500 手册](../guides/math500.md)提供可运行示例与正式流程。[API 参考](../api/reference.md)列出参数和返回值。记录 CPU、GPU 和离线评分实测。

本设计要让同一批题目能在固定任务、评分方法和总预算的条件下比较不同 Policy。第一次交付聚焦数值问答、单次强制作答和离线评分。更换数据格式、模型或评分容差时，只调整各自的适配器或配置。

## 1. 先看一道题如何走完整个流程

以 `7 × 8` 为例。Dataset 将题目交给 Task，把标准答案 `56` 留给评估端。Workflow 先预留补答预算，再执行推理。后续有三种典型结果。

| 推理结束时的输出 | Workflow 的选择 | Evaluator 的结果 |
|---|---|---|
| 已有 `\boxed{56}`，刚好达到硬上限 | 直接采用自然答案 | 正确 |
| 已有 `\boxed{54}`，模型发出 EOS | 直接采用自然答案，不能根据对错重试 | 错误 |
| 只有中间步骤，模型发出 EOS | 若允许且有额度，发起一次独立补答 | 补答 `56` 判对，补答仍无效则判错 |

**结束原因、答案有效性、答案正确性分别由 VBL、Answer Contract 和 Evaluator 给出。** 改动参考答案不得改变 Prompt、配额、候选集合或生成结果。

```mermaid
flowchart TD
  D[Dataset Adapter] --> I[TaskInput]
  D --> R[Reference]
  I --> T[Task / Prompt Builder]
  T --> W[Workflow / BudgetPlanner]
  W --> X[推理池 / Policy + Runner + VBL]
  X --> C[解析自然答案]
  C -->|有效| P[Prediction]
  C -->|无效，允许补答且有额度| F[Finalizer]
  C -->|无效，无法补答| U[记录未作答原因]
  F --> A[独立补答池 / Fixed + Runner + VBL]
  A --> V[解析补答，至多一次]
  V --> P
  U --> P
  P --> E[Evaluator]
  R --> E
  E --> M[逐题评分与汇总]
```

两个阶段共用同一个模型实例。Model Adapter 处理模板、Token 和上下文，Answer Contract 分别解析两个阶段的输出。上图展示正常执行路径，异常处理见第 5 节。

## 2. 模块职责与依赖

| 模块 | 负责的工作 | 公开给调用方的主要对象 |
|---|---|---|
| `vbl_datasets` | 按行读取数据、映射字段、校验身份、分批、分离参考答案 | `GSM8KAdapter`、`JsonlAdapter`、`Sample`、`Reference` |
| `vbl_tasks` | 定义输入、构造任务消息、声明补答指令、解析及规范化输出 | `TaskInput`、`NumericTask`、`MathTask`、`PromptBuilder`、`FinalizationSpec`、`AnswerContract`、`AnswerResolution` |
| `vbl_workflows` | 规划跨阶段预算、组装请求、驱动两个池、合并和保存结果 | `ReasoningWorkflow`、`BudgetPlanner`、`StageExecutor`、`Finalizer`、`WorkflowResult` |
| `vbl_evaluation` | 按样本键匹配标签，统一评分，汇总指标及离线重评 | `Evaluator`、`NumericScorer`、`MathScorer`、`build_scorer`、`ScoreResult`、`EvaluationReport` |
| 现有 `vbl.models` 与后端 | 编码、解码、上下文校验、执行支持的解码约束 | `ModelAdapter`、`GenerationRequest`、`StructuredOutputConstraint` |
| 现有 `vbl_policies` 与 `vbl.control` | 依据池内观察分配额度，提交控制操作 | `FixedPolicy`、`Policy`、`Runner` |
| 现有 `vbl` 核心 | 逐 Token 授权、结算、生命周期和事件 | `VBLRuntime`、`PoolSpec`、`QuerySpec`、`GenerationResult` |

**依赖方向。** 应用装配数据集、任务、模型、工作流和评估器。Dataset 与 Workflow 依赖 Task 定义的轻量输入类型。Task 只用标准库，约束由普通数据描述，Workflow 将其转换为后端请求。Workflow 不导入数据集实现或评分器。Evaluator 通过只读字段协议接收预测与标签，也能从文件构造相同视图。离线评分无需导入工作流或模型库。

核心和策略包不反向导入四个上层包。Task 不读数据文件、不调用 Runtime。Workflow 不接收整条 Sample。已有手动控制、增量事件与 `run_fixed()` 入口保持可用。

## 3. 数据与任务契约

### 3.1 数据进入应用时即分流

在一个数据集版本和 split 内，`sample_id` 必须是非空、唯一且稳定的字符串。跨数据集关联使用 `(dataset_id, split, sample_id)`，其中 `dataset_id` 标识确切版本。不同运行通过 `run_id` 隔离。评分按键连接，不能依赖行号或批内顺序。

| 字段 | 本地 GSM8K JSONL | 原始 GSM8K JSONL | 自定义 JSONL 示例 |
|---|---|---|---|
| 样本 ID | `problem_id` | 已有 ID 或固定版本内的原始行号 | `id` |
| `inputs.question` | `question` | `question` | `problem` |
| `Reference.answer` | `gold_answer` | `answer` 最后一个 `####` 后的答案 | `solution` |
| `Reference.solution` | 可选 `answer_text` | 可选原始解题过程 | 可省略 |

- `Sample` 包含 `task_input`、可空的 `reference` 和来源信息。`TaskInput` 只保留身份与明确列入输入的字段。标签、解析过程、原始行和任意附加字段不进入 Prompt、Query 元数据或 `PolicyContext.query_data`。
- 逐行读取，按批提供 `inputs` 和单独的 `references`。跨批检查重复键。坏 JSON、缺少必需输入或重复 ID 报出文件、行号及原因。没有标签可正常生成。标签损坏单列为不可评分，避免改用题面中的数字。
- 一个 Workflow 批次对应一个数据集版本和 split。应用选择批大小并保留原始顺序。按题配置预算时，尾批按实际条数计算。全数据集固定总额须先在应用层拆成批次总额，避免每批重复使用全局额度。

### 3.2 Task 与模型的分工

`NumericTask` 组合输入校验、`PromptBuilder`、`NumericAnswerContract` 与 `FinalizationSpec`。Prompt 要求完整的盒装数值，补答指令要求只给数字。创建 Task 时检查提示要求、自然格式、补答格式和约束是否一致，并记录版本。

- Task 产生单条用户内容和可选系统消息，适配当前 `ModelAdapter.render()`。模板、特殊 Token、EOS 和上下文上限由模型侧确定。
- 工作流的模型适配代码调用 `prepare()`，将校验过的 Prompt IDs 保存为不可变序列，并用同一序列提交请求。`GenerationResult` 只提供输出 IDs，无法事后还原原始 Prompt。
- 模型输出解释器依据渲染后的前缀与实际输出分出可见回答。普通模型默认使用全部可见文本。在[标记模式](../guides/model-compatibility.md)下，若模板已打开 `<think>`，仅从对应关闭标记之后解析自然答案。缺少关闭标记视为回答尚未出现。中间推理中的盒装数值不能提前结束任务。解析视图的处理不修改原始 IDs 或计费。
- `FinalizationSpec` 描述补答文本。模型侧负责必要的思考结束标记与后缀编码，使用明确的模型配置并保留实际拼接序列。换模型后重新渲染和编码。

### 3.3 Answer Contract

两个纯解析入口 `resolve_reasoning(visible_text)` 和 `resolve_final(text)` 返回同一结构。`AnswerResolution` 保留 `valid`、`status`、`raw`、`extraction`、`canonical`、`rendered`。无效时规范值与展示值为空，状态区分空输出、缺少答案、格式错误、非法数值和思考未结束。

| 环节 | 首版规则 |
|---|---|
| 自然答案 | `numeric_boxed@1` 查找可见回答中最后一个完整的 `\boxed{...}`，按花括号深度识别嵌套分数。无完整盒子时不猜测最后一个数字 |
| 强制作答 | 只解析本次新增输出。去除首尾空白后必须整体符合数值语法，不允许单位、解释或额外答案 |
| 规范化 | 用 `Decimal` 和 `Fraction` 处理整数、小数、科学计数、合法千分位、分数和百分数。自然格式另支持 LaTeX 分数。拒绝零分母及非有限数 |
| 展示 | `0.5`、`50%`、`1/2` 的规范形式均为字符串 `1/2`，统一渲染为 `\boxed{1/2}` |
| 兼容 | 需要复现历史输出时单独选择 `numeric_hash@1`。数据中的 `####` 参考答案标记不会自动切换模型输出协议 |
| 数学符号任务 | `math_boxed@1`（`MathTask` / `MathAnswerContract`）保持纯标准库实现，按花括号深度提取最后一个完整 `\boxed{...}` 并做 LaTeX 规范化；补答采用 `prompt_only`（如 64 Token），评测层由 `MathScorer`（`math_equivalence`）执行规范化精确匹配与 `math_verify` / `sympy` 符号等价校验 |

规范化函数由预测解析和数值评分共享。Contract 既不接收标准答案，也不决定何时开启补答。达到输出上限时仍按已生成的文本判断格式，保留结束原因，供分析数值可能被截短的情况。

## 4. 跨阶段预算

预算单位为每批接受的输出 Token。设 `N` 为本批准入样本数，`M` 为推理结束后缺少有效答案且允许补答的条数，`K` 为单题补答上限，`Br` 和 `Ba` 分别为推理和补答预算，`B` 为批次总额。

### 4.1 先预留，后分配

| 作答模式 | 推理前预留的 `Ba` | 推理结束后对候选题的分配 |
|---|---:|---|
| `none` | 0 | 关闭补答 |
| `guaranteed` | `N × K` | 每个候选题分配 `K`，已获得自然答案的预留保持未消费 |
| `best_effort` | 指定共享额度 `A`，满足 `0 ≤ A ≤ N × K` | 当 `M > 0` 时，对 `min(A, M × K)` 做整数均分，按样本 ID 字符串升序分配余数 |

`guaranteed` 保证每题有一次补答额度，格式和正确性仍须分别检查。推理结束前不能根据未知的 `M` 缩减预留。没有候选或没有正额度时跳过补答池，预算表保留完整预留与剩余。

每批只接受一种预算入口。所有预算都是非负整数，启用补答时 `K` 为正整数。配置冲突或总额不足以支付预留时，在首个 Query 提交前拒绝。

| 入口 | 计算规则 | 32 题、`guaranteed`、`K = 16` |
|---|---|---|
| 固定 `reasoning_budget` | `B = Br + Ba` | `Br = 4096`，预留 512，总计 4608 |
| 固定 `total_budget` | `Br = B - Ba` | `B = 4096`，预留 512，推理可用 3584，均分每题 112 |

比较不同 Policy 时优先固定总输出预算，同时固定补答模式、采样配置和批次顺序。显式 Fixed 配额必须覆盖本批每个样本，逐条不超过推理硬上限，合计不超过 `Br`。未指定时按注册顺序均分，沿用当前 Fixed 的余数规则。

### 4.2 一个可以逐题核账的例子

设 `N = 4`、`B = 45`、`best_effort`、`A = 5`、`K = 4`。推理池 40，Fixed 每题 10。四条推理都已终止，`b`、`c`、`d` 需要补答。预留的 5 个补答 Token 按 ID 分成 2、2、1。

| ID | 推理实耗 | 推理结果 | 补答配额 | 补答实耗 | 最终来源 |
|---|---:|---|---:|---:|---|
| a | 6 | EOS，有效 | 0 | 0 | `natural` |
| b | 10 | 额度用完，无答案 | 2 | 2 | `forced` |
| c | 7 | EOS，格式错误 | 2 | 1 | `forced` |
| d | 10 | 额度用完，无答案 | 1 | 1 | `unanswered`，补答无效 |

推理实耗 33，补答实耗 4，总实耗 37，剩余 `7 + 1 = 8`。两个池的余额独立保留，始终不跨池转移。该算例的 Fixed 不再次分配余额，动态策略可在推理池内续额。多次 Prefill 的输入长度和用时单列。

## 5. Workflow 执行与失败处理

### 5.1 统一执行入口

`run` 按顺序调用下列分阶段方法。阶段之间传递带批次身份、配置和样本键的只读结果，拒绝拼接不同批次的中间结果。

```text
run(inputs, *, total_budget | reasoning_budget, reasoning_hard_cap)
  plan_budget(inputs, ...)             -> BudgetPlan
  run_reasoning(inputs, plan)          -> ReasoningResult
  select_candidates(reasoning)         -> 候选与跳过原因
  run_finalization(candidates, plan)   -> FinalizationResult
  combine(reasoning, answers)          -> WorkflowResult
```

支持特征观测的策略可以先完成注册，再在决策前读取隐藏状态。一次性分配用 `DeferredFixed` 接收经校验的完整配额，计划成功后才归档。动态轮次保留实际授权、已消费和归还数据。`StageRun.diagnostics` 分开统计模型观测与策略计算，补答仍走独立 Fixed 池。详见[观测接口](../guides/backend.md#5-在同一请求上读取隐藏状态)。

Workflow 持有调用方提供的 Runtime 引用、与后端匹配的模型适配器、Task、推理 Policy 和补答配置。每阶段使用独立池，Query ID 由运行、批次、阶段和批内位置生成，另存样本键映射。用户提供的 Fixed 额度按样本 ID 查询，执行前转换为内部 Query ID。

### 5.2 预检与请求构造

1. 检查非空输入、唯一 ID、预算与配额、任务格式、模型协议及后端能力。`constrained` 将 Contract 声明的数值正则传给后端，能力不支持时立即失败。`prompt_only` 明确省略解码约束，两种模式都要做最终解析。`none` 不要求补答能力。
2. 记 Prompt 长度为 `P`、推理 Query 的硬上限为 `H`、补答后缀长度上界为 `Imax`、模型有效窗口为 `C`。推理请求须满足 `P + H ≤ C`。`guaranteed` 在推理前还要保证 `P + H + Imax + K ≤ C`。后缀上界包含可能追加的模型控制 Token。无法满足时拒绝整批，不截断输入。
3. 保存原始输入 IDs 和推理结果。补答使用 `prompt_ids + reasoning_output_ids + suffix_ids` 作为新 `GenerationRequest.prompt_token_ids`。原始序列包含后端已接受的终止 Token，禁止把推理文本解码后再编码拼接。
4. 提交前用实际前缀长度加本题补答硬上限再次检查窗口。`best_effort` 中超限者记录 `context_limit`，原分配保留未消费，不再均分。`guaranteed` 中若实际长度超过预检上界，按模型协议错误停止并保留诊断。

当前 [Transformers 后端](../guides/backend.md) 拒绝结构化解码，使用 `prompt_only`。补丁版 vLLM 已验证 `choice` 和数值 `regex`。Fake 用测试适配器和预设 Token 轨迹验证控制流程，不承担真实解码约束验证。

### 5.3 从推理终态选择补答候选

先检查请求状态，再检查答案，最后决定补答。首版对两个边界情况采用以下默认值。显式零推理额度允许直接使用已预留的补答额度，策略主动结束则默认不补答。两项行为都要在运行配置中留痕。

| 状态 | 处理 |
|---|---|
| 等待额度、Hold、仍有在途 Token | 不解析为最终答案，不创建新 Query。直接控制时可对原请求续额 |
| `ERROR`、`CANCELLED`、`POOL_CLOSED` | 保留运行失败或取消原因，不自动补答 |
| 正常终态且自然答案有效 | 直接采用，来源 `natural`，不读取标签 |
| `EOS`、`HARD_CAP`、`BUDGET`、`POOL_BUDGET` 且无有效答案 | 进入候选。显式零推理配额按 `BUDGET` 跳过推理，也可使用预留补答额度 |
| `POLICY` 且无有效答案 | 默认尊重主动结束，只有显式开启 `finalize_on_policy_finish` 才补答 |
| 候选但模式关闭、分得零额度或上下文不足 | 来源 `unanswered`，区分 `disabled`、`no_credit`、`context_limit` |
| 补答已完成 | 有效则来源 `forced`，无效则 `unanswered` 并保存解析原因，禁止再次补答 |

### 5.4 执行器与资源所有权

- `StageExecutor` 复用 `PoolSpec`、`QuerySpec`、`Runner` 和策略协议。已有 `run_fixed()` 适合统一硬上限的批次。补答按题设置 `hard_cap = allocation`，用公共 Runner 直接驱动 `FixedPolicy`，避免统一大上限导致短请求被上下文检查误拒。零补答额度不提交请求。
- 每个阶段结算后，在释放池前保存逐题结果、配额和最终快照。检查 `in_flight = 0`、每池 `consumed = Σ len(output_ids)`、`Cr ≤ Br`、`Ca ≤ Ba`、`Cr + Ca ≤ B`。空补答阶段使用零实耗，不虚构池 ID。
- `COMPLETE` 与 `BUDGET_EXHAUSTED` 后均逐题检查终态。同步批处理遇到 `WAITING_FOR_CONTROL` 抛出 `NoProgress` 并清理本阶段。需要外部继续控制时仍可使用原有手动接口。
- 阶段负责关闭自己创建的 Runner、日志订阅与池。注册、执行或记录异常时保留失败上下文并清理，调用方持有的 Runtime 可继续使用。中断导致的部分结果标记为不完整，不能当成完整实验发布。

## 6. 预测归档与独立评分

### 6.1 可重放的输入和输出

| 产物 | 生产者 | 主要内容 |
|---|---|---|
| `run_config.json` | 应用 | 格式版本、运行 ID、数据指纹与 split、样本顺序和批次边界、模型与模板、后端、两阶段采样参数和种子、Task 与 Contract 版本、预算和策略 |
| `predictions.jsonl` | Workflow | 每样本一个 `Prediction`，含身份、两阶段记录、两次解析结果、最终答案、来源、未作答原因及实耗。没有补答时该阶段为空 |
| `workflow_summary.json` | Workflow | 每批计划、实际消耗、未用额度、额外输入长度、耗时、阶段状态、失败计数及全局合计 |
| 分阶段 `events.jsonl` | 可选 Recorder | 按批次和池分目录的 VBL 增量事件与控制记录 |
| `scores.jsonl`、`evaluation_summary.json` | Evaluator | 逐题正确性、不可评分原因、评分方法与容差、各指标的分子分母 |

`StageResult` 记录 Query ID、提交的输入 IDs、输出 IDs、文本、结束原因、分配额度、硬上限及 Prefill 次数。原始 IDs 用于核账和复查。`answer_prefill_input_tokens` 汇总实际进入补答 Prefill 的请求输入长度，表示逻辑输入规模。`GenerationResult.prefill_count` 是次数，不能据此推断 GPU 实际计算了多少 Token。

预测文件不含标签或正确性。评估从原数据集单独读取 Reference，核对数据版本、样本键、运行完整性和格式版本。重复键拒绝评分，缺失及多余标签分别报告。每次重评写入独立评估目录，保持原预测文件不变。

### 6.2 正确性与统计口径

`NumericScorer` 是唯一比较预测值和参考值的组件。默认相对容差 `1e-4`、绝对容差 `1e-8`。对规范化后的数值 `x` 与 `y`，判断 `|x-y| ≤ max(abs_tol, rel_tol × max(|x|, |y|))`。严格模式直接比较规范化分数。自然阶段与最终答案调用同一个 Scorer。先检查标签是否可解析，缺失或非法时 `scorable=false`、`correct=null`。

设 `N` 为完整批次的样本数，`L` 为有可评分标签的样本数，`F` 为实际提交补答的样本数。无效答案和未作答在有标签时计错。零分母的指标返回 `null` 并保留计数。技术失败与取消单独报告，存在不完整批次时不发布全量准确率。

| 指标 | 计算方法 |
|---|---|
| `reasoning_accuracy`、`accuracy` | 自然阶段、最终阶段各自答对的题数除以 `L`，二者分母一致 |
| `natural_completion_rate` | 推理阶段因 EOS 结束的条数除以 `N` |
| `reasoning_valid_rate`、`final_valid_rate` | 自然答案、最终答案各自有效的条数除以 `N` |
| `forced_answer_rate`、`forced_answer_accuracy` | `F / N`，以及实际补答且答对的条数除以实际补答且有标签的条数 |
| `unanswered_rate` | 最终无有效答案条数除以 `N`，包含尝试补答但格式仍无效的样本 |
| `budget_utilization` | 两池实际输出之和除以总输出预算 |
| `correct_per_1k_tokens` | 可评分样本的正确数乘 1000，除以同一组样本的两阶段实际输出之和 |

跨批汇总先累加分子和分母，再计算比例，避免尾批与整批权重相同。追加或修改评分容差只重跑 Evaluator。变更答案提取规则需显式重新解析原输出并记录新 Contract 版本。修改 Prompt、补答规则或 Policy 会改变生成路径，需要重新推理。

## 7. 使用与扩展边界

示例按题计算总额，每题 128 个输出 Token 中包含最多 16 个补答 Token。假定应用已创建 `runtime` 和匹配的 `model_adapter`，且后端支持所选解码约束。完整导入和无 GPU 用法见[使用指南](../guides/task-workflow.md)。

```python
dataset = GSM8KAdapter(path="data/gsm8k/test.jsonl", split="test")
workflow = ReasoningWorkflow(
    runtime=runtime,
    model_adapter=model_adapter,
    task=NumericTask.boxed(),
    reasoning_policy=FixedPolicy(),
    answer_budget=AnswerBudget.guaranteed(max_tokens=16),
    finalization_mode="constrained",
)
evaluator = Evaluator(scorer=NumericScorer())
for batch in dataset.iter_batches(batch_size=32):
    result = workflow.run(
        batch.inputs,
        total_budget=128 * len(batch.inputs),
        reasoning_hard_cap=256,
    )
    report = evaluator.evaluate(result.predictions, batch.references)
```

| 变化 | 需要调整的部分 | 保持不变的部分 |
|---|---|---|
| 同一题型换数据文件或字段 | 路径或 Dataset Adapter | Task、Workflow、Policy 和 Scorer |
| Qwen 换带思考模板的模型 | 权重路径、模型协议、上下文校验 | 数据字段、数值契约和评分规则 |
| 换后端 | 引擎构造、明确选择可用的约束模式 | 任务语义和两池预算规则 |
| 换自然答案格式 | Prompt 与对应 Contract | 数值比较和执行层 |
| 数值题换选择题 | 输入映射、Task、Contract、补答约束和 Scorer | 两阶段流程、策略接口、VBL |
| 更换推理策略 | 推理 Policy 及其允许使用的观察字段 | Task、补答策略和 Evaluator |
