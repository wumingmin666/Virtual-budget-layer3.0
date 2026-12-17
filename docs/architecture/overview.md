# VBL Runtime v0.3 架构设计

VBL 把输出 Token 预算落实到模型的执行边界。给一条请求再发 16 个 Token 时，后端保留原请求、KV 和随机采样状态。应用可以手动控制，也可以交给同步 Runner。核心只需要 Python 标准库。

## 从样本到答案

```mermaid
flowchart TD
  Data[Dataset Adapter] -->|TaskInput| Task[Task / Prompt Builder]
  Task -->|Messages| Model[Model Adapter]
  Model -->|GenerationRequest| Flow[Workflow]
  Flow -->|提交 Query| RT[VBL Runtime]
  Policy[Policy] <-->|PolicyContext / PolicyDecision| Runner[Controller]
  Runner --> RT
  RT -->|GenerationResult| Contract[Answer Contract]
  Contract -->|自然答案无效且可补答| Finalizer
  Finalizer -->|独立请求| Flow
  Contract -->|解析结果| Prediction
  Prediction --> Evaluator
  Data -->|仅供评分的 reference| Evaluator
```

| 边界 | 责任 | v0.3 的落点 |
|---|---|---|
| 数据集 | 将字段映射为 Sample，输入和标签分开 | `GSM8KAdapter`、`JsonlAdapter` |
| 任务 | 将任务输入组织成消息，决定生成的目标 | `NumericTask`、`MathPromptBuilder` |
| 模型 | 处理 Tokenizer、模板、特殊 Token 和上下文限制 | 通用 Model Adapter |
| Workflow | 创建请求、拆分多阶段总预算、选择策略 | `ReasoningWorkflow`、`BudgetPlanner`、`Finalizer` |
| Policy | 根据只读观察决定发放、回收、暂停或终止 | [八种策略](../policies/README.md)、批次工厂和通用策略协议 |
| 运行时 | 执行控制操作，约束每次输出，报告结果 | vbl |
| 推理引擎 | 保存模型状态、执行计算和采样 | Fake、Transformers、打补丁的 vLLM |
| 答案与评估 | 检测、规范化、独立评分 | `NumericAnswerContract`、`Evaluator`、`NumericScorer` |

## 运行时的所有权

```mermaid
flowchart LR
  A[手动控制] --> R[Public API / Runtime]
  P[外部 Policy] <--> C[同步 Runner]
  C --> R
  R --> T[Transaction]
  T --> L[Pool 账本与生命周期]
  R --> B[Backend Adapter]
  B --> G[Budget Gate]
  G --> L
  L --> J[Event Journal]
  J --> C
  J --> D[JSONL 诊断]
```

- Runtime 持有后端、池和 Query 索引。每个池固定绑定一个后端。同一后端可服务多个池，推进单位是后端。控制操作只涉及一个池。
- Ledger 保存唯一一份账户。生命周期、事务、执行结算在同一池锁中修改状态。策略、模型、文件读写都在锁外进行。
- 后端持有请求、采样器、KV、实际输出与执行统计。Gate 只给执行线程授权。后端不得复制预算或在等待时重新提交。
- Runner 通过公共接口驱动后端，观察事件并调用策略。具体策略和批处理入口位于 vbl_policies，vbl 不反向导入它。计数读取不访问后端。JSONL 写入由独立的有界消费者完成。

## 可选的模型状态观测

在[受支持的后端](../guides/backend.md#5-在同一请求上读取隐藏状态)上，手动控制方可以显式调用 `runtime.observe`。策略则通过 `observations(context)` 声明目标，由 Runner 将临时特征交给本次决策。后端只读入已知前缀，不产生输出。获得许可后可从已保存的向量继续采样。特征视图与增量事件分开，预测网络和训练流程仍属于各自的方法。

[方案 D](single-model-hidden-state.md)描述后端细节和控制边界。[方法目录](../policies/README.md)列出各方法当前实际使用的特征。

## 执行边界

```mermaid
sequenceDiagram
  participant C as 控制方
  participant L as Pool
  participant B as Backend
  participant G as Gate
  C->>L: 原子 Grant
  B->>G: reserve
  G->>L: remaining 转入 in_flight
  alt Permit
    B->>B: 推理一步
    B->>G: settle 或确认未接受后 refund
    G->>L: 计费或退款，必要时结清
  else Blocked
    B->>B: 保留状态并跳过
  else Closed
    B->>B: 归档与释放
  end
```

等待续额仍是同一 Query。自然结束、取消或主动终止后，原 Query 不可恢复。生成结束、答案合法、答案正确是三个独立判断。EOS 只能说明模型结束，不能证明已给出合法答案。

## 两阶段数值问答

上层的职责、接口和预算规则详见 [Task 与 Workflow 架构](task-workflow.md)。运行示例见[使用指南](../guides/task-workflow.md)。

Task 定义 Answer Contract。Workflow 在推理前按作答模式预留 Answer Pool 额度，将其余预算交给推理池。推理结束后，Workflow 用 Contract 检查自然答案，选择需要补答的样本。Finalizer 拼接原始输入、已生成推理和指令的精确 Token IDs，建立独立 Query，后端重新 Prefill。每题至多补答一次。两池各自独立结算。总输出消耗是两池实际消耗之和，额外 Prefill 单列。解码约束由任务声明、后端执行，合法性与规范化由 Contract 负责。Evaluator 单独接收标准答案。跨池总额约束由上层保证。

未来增加数据格式、任务、模型协议、推理引擎、算法时，分别扩展 Dataset Adapter、Task、Model Adapter、Backend Adapter、Policy。Predictor 属于策略侧，检查点和训练特征兼容性由其调用方负责。核心不解析题型、模型思维链或评分标签。

[动态预算策略架构](policies.md)定义了八种方法、按批次创建策略的方式和每种方法独立训练预测器的边界。当前实现范围见[方法目录](../policies/README.md).

## 六个可以独立替换的部分

| 替换目标 | 修改位置 | 应保持稳定的契约 |
|---|---|---|
| 同类数据集 | Dataset Adapter 的字段映射与数据路径 | TaskInput |
| 任务类型 | 上层 Task、Prompt、Answer Contract 和 Evaluator | 模型消息与推理请求 |
| 模型 | 权重路径、ModelAdapter 特殊协议 | GenerationRequest、GenerationResult |
| 引擎 | BackendAdapter 与能力声明 | Gate 逐 Token 授权和结算 |
| 预算算法 | 外部 Policy 实现 | PolicyContext 与 PolicyDecision |
| 评价标准 | 上层 Evaluator | 规范化答案与参考标签 |

## 继续阅读

- [核心机制与并发语义](runtime.md) 提供账户示例、状态图和并发规则。
- [API 参考](../api/reference.md) 列出公共类型、错误和资源所有权。
- [扩展指南](../guides/extension.md) 演示替换数据格式、模型和后端。
