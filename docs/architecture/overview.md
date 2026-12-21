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
| 任务 | 将任务输入组织成消息，决定生成的目标 | `NumericTask`、`MathTask`、`MathPromptBuilder` |
| 模型 | 处理 Tokenizer、模板（含 `chat_template_kwargs`）、特殊 Token 和上下文限制 | 通用 Model Adapter |
| Workflow | 创建请求、拆分多阶段总预算、选择策略 | `ReasoningWorkflow`、`BudgetPlanner`、`Finalizer` |
| Policy | 根据只读观察决定发放、回收、暂停或终止 | [八种策略](../policies/README.md)、批次工厂和通用策略协议 |
| 运行时 | 执行控制操作，约束每次输出，报告结果 | vbl |
| 推理引擎 | 保存模型状态、执行计算和采样 | Fake、Transformers、打补丁的 vLLM |
| 答案与评估 | 检测、规范化、独立评分 | `NumericAnswerContract`、`MathAnswerContract`、`Evaluator`、`NumericScorer`、`MathScorer` |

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

## 项目目录


```text
vbl-runtime-v03/
├── src/
│   ├── vbl/                         # core、control、backends、models、observation
│   ├── vbl_datasets/                # 样本适配，分离输入与参考答案
│   ├── vbl_tasks/                   # Prompt、Answer Contract、补答指令
│   ├── vbl_workflows/               # 分阶段执行、预算拆分、补答
│   ├── vbl_evaluation/              # 评分与重新评分
│   ├── vbl_policies/                # 八种方法，其中六种拥有私有 Predictor
│   └── vbl_experiments/             # 资源解析、运行、训练编排、归档
├── configs/
│   ├── paths.example.json           # 可提交的资源根目录示例
│   ├── paths.local.json             # 本机覆盖，忽略提交
│   ├── datasets/  models/  backends/
│   ├── tasks/  sampling/  workflows/  evaluation/
│   └── policies/  predictors/
├── experiments/                     # 研究方案，只存配置和说明
│   ├── gsm8k/<model>/               # 如 qwen2.5-1.5b-instruct、deepseek-r1-distill-qwen-1.5b
│   │   ├── base.json                # 数据、模型、任务、采样和对照条件
│   │   ├── collect.json             # 共用原始轨迹
│   │   ├── main.json                # 八种方法对照
│   │   ├── fake.json                # 仅用于开发
│   │   └── train/<method>.json      # 六份私有训练入口
│   └── math500/<model>/             # 如 qwen3-8b-nothink、qwen3-8b（含 base/collect/main/train）
├── scripts/                         # prepare_gsm8k.py、prepare_math500.py、collect.py、train.py、run.py、evaluate.py
├── tools/                           # 可选，正式执行链路不导入
│   ├── analysis/                     # 通用汇总、统计、绘图
│   ├── policies/greedy_finish/      # 校准、回放、调度诊断
│   ├── policies/greedy_gain/        # 离线分配回放
│   ├── benchmarks/         # 性能测试
│   └── …                            # 按实际用途增加
├── data/                            # 用户数据集，按数据集和版本组织
├── models/                          # 用户模型，生成模型放在 llm/ 下
├── artifacts/                       # trajectories/、features/、predictors/
├── results/                         # experiments/、development/
├── logs/  .cache/                   # 环境日志、可再生缓存
├── adapters/vllm/                   # 补丁、锁文件、准备程序
├── tests/                           # 对应源码模块，另设跨模块验收
├── examples/                        # 教学程序与微型样例
├── docs/
│   ├── architecture/  guides/  api/  policies/
│   └── assets/  developer-site/
└── README.md、pyproject.toml、MANIFEST.in、uv.lock、.gitignore、.github/
```

同一行并列的名称表示同级目录。目录按实际内容建立，不预建空方法或空数据集。`.venv/`、`.deps/`、测试缓存及构建产物保留本机用途。`src/vbl/models/` 是 Python 模型适配代码，根目录 `models/` 是权重入口，`configs/models/` 存放可移植的模型描述。

## 方法与实验的职责

策略选择分配规则，Predictor 的标签、网络与权重由各方法维护。Experiment 只编排公共条件、资源和归档。详见[策略生命周期](policies.md)、[算法开发规范](../guides/algorithm-development.md)和[模型接入](model-onboarding.md)。

## 资源与归档



```text
artifacts/
├── trajectories/<dataset>/<model>/<raw-version>/        # 六种学习方法的共享原始轨迹
├── features/<dataset>/<model>/<method>/<version>/       # 方法私有特征，再按摘要分目录
├── derived/<dataset>/<model>/<method>/<raw-version>/    # 私有补答、评分或标签，按摘要分目录
└── predictors/<dataset>/<model>/<method>/<version>/     # 可直接推断的预测器
```

采集版本与预测器版本可以不同。特征缓存使用来源轨迹的版本目录，按方法需要生成。各产物通过摘要关联。数据处理版本另记入各自清单。模型和数据集名称使用逻辑 ID，平均预算和时间片不进入 Predictor 路径。每种方法独立训练、存储和加载 Predictor。共享相同训练题目不能代替权重归属校验。

实验入口校验版本目录中的 publication.json、predictor.json、training_config.json、selection.json 和所有权重文件。推理时只加载入选的预测头。轨迹和离线特征无需随推理部署。

训练完成后，产物按版本发布。实验通过方法、模型和版本选择权重，并记录文件摘要。已发布版本不可覆盖，重新训练时选择新的版本号。

加载时校验方法所有者、模型与分词器文件指纹、模板、特征位置、权重摘要、采样协议和预测覆盖范围。模型迁址不触发重训。在兼容协议下，单题上限在训练覆盖范围内、平均预算改变或时间片改变均可复用当前权重。超出覆盖范围、权重损坏或基础模型不匹配时预检失败。正式入口要求训练和评估数据集标识与版本匹配。

## 实验定义、必要依赖与归档

组件配置定义每个组件的行为，实验定义选择组件和实验矩阵。`configs/policies/` 管调度时间片及槽位，`configs/predictors/<method>/` 管模型特征、标签、网络与训练参数，`configs/workflows/` 管推理采样及补答。`experiments/` 内的 `base.json` 固定对照条件，分阶段的配置显式引用公共条件并声明差异。展开后保存配置快照，遇到未知字段、重复方法、相互矛盾的参数或缺失权重时在执行前报告。

| 场景 | 所需入口与依赖 | 可以缺省 |
|---|---|---|
| 手动控制或 Fixed + Fake | VBL、对应接口、Fake | GPU、神经网络库、实验包、数据集、权重 |
| 已训练的 GreedyFinish 推断 | 支持观测的生成后端、Policy、预测网络及正式权重 | 训练包、训练数据、回放、评分和分析工具 |
| 采集与训练 | `scripts/collect.py` 只读取实验级采集配置，`scripts/train.py` 加载对应方法的准备与训练代码 | 测试集、事后绘图、正式对照结果。缓存完整时可跳过重复采集 |
| 正式 GSM8K 对照 | `scripts/run.py` 加载任务、工作流、方法和评估，按题归档与评分 | 重新训练、回放、Bootstrap、可视化、测试代码 |
| 独立重新评分 | `scripts/evaluate.py`、预测归档、参考答案和评分配置 | 基础模型、生成后端、Predictor |
| 可选研究与开发 | `tools/`、`tests/`、`examples/` 各自声明依赖 | 常规统计按归档读取。模型诊断与调度回放另选所需权重或策略 |

一次正式对照按 `results/experiments/<dataset>/<model>/<run_id>/runs/<method>/budget-<n>/seed-<s>/` 组织。运行根保存配置、资源与源码指纹、版本和矩阵清单。各单元保存逐题结果、评分、预算与耗时。核对样本覆盖、预算、评分及文件完整性后才写完成标记。中断时只跳过身份一致且校验通过的完整单元。评分变更另存评估版本，保留原结果。

| 归档级别 | 新增内容 | 适用场景 |
|---|---|---|
| Basic（默认） | 预测、参考键、结束原因、补答状态、消耗、评分、调用统计、耗时、完整性信息 | 常规实验与独立重评分 |
| Decision | 候选、已用额度、槽位、余额、排序与分数、回退、实际提交的授权及结果 | 核查排序是否影响配额 |
| Trace | 逐 Token 提交、在途状态、暂停恢复、生命周期和完整控制事件 | 后端调试与预算审计 |

归档级别只影响持久化。各级保留运行时需要的内部事件、预算检查及策略决策。工具遇到记录不足时明确说明无法计算的指标，避免将缺失数据视为零。正式实验完成标记不依赖任何可选分析的成功与否。

## 继续阅读

- [核心机制与并发语义](runtime.md) 提供账户示例、状态图和并发规则。
- [API 参考](../api/reference.md) 列出公共类型、错误和资源所有权。
- [扩展指南](../guides/extension.md) 演示替换数据格式、模型和后端。
