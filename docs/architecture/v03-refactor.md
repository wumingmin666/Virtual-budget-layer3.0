# vbl-runtime-v03 重构架构设计


## 1. 设计决定

本次重构保留 v03 的预算语义、Runner、后端接口和已验证的算法。目标是让研究者可以独立替换数据集、模型、策略与实验配置，并能在只持有正式权重时完成推理。实际运行命令见[实验指南](../guides/experiments.md)。

| 研究者要做的事 | 应改动或选择的部分 | 可直接复用的部分 |
|---|---|---|
| 将平均预算从 128 调到 192 | 实验矩阵 | 已训练的 GreedyFinish、单题上限和任务 |
| 改变排序或限制活跃请求数 | 方法的优先级、调度代码或策略配置 | VBL、已有预测分布和兼容权重 |
| 改为另一种 Hidden State 或输出窗口 | 该方法的 Predictor、标签和训练配置，重新训练并发布新版本 | 数据划分、兼容的原始轨迹 |
| 更换数据集 | 放置数据文件，登记分区及字段映射，按需配置 Task 和评分 | 通用运行框架、适用的已有适配器 |
| 更换基础模型 | 配置模型目录、登记模型与模板，学习型方法选择匹配的权重或重新训练 | VBL、调度算法、数据集划分 |
| 增加事后日志统计 | `tools/`，确认已有记录粒度足够 | 已完成的运行结果 |

**命名只保留一套。** 公开类名使用 `FixedPolicy`，批量入口使用 `run_fixed`，机器标识使用 `fixed`。

## 2. 项目目录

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
│   └── gsm8k/qwen2.5-1.5b-instruct/
│       ├── base.json                # 数据、模型、任务、采样和对照条件
│       ├── collect.json             # 共用原始轨迹
│       ├── main.json                # 八种方法对照
│       ├── fixed/run.json
│       ├── greedy_finish/           # train.json、run.json
│       ├── knapsack_finish/  greedy_gain/
│       └── live_finish/  live_correct/  live_gain/
├── scripts/                         # collect.py、train.py、run.py、evaluate.py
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
│   ├── plans/
│   └── assets/  developer-site/
└── README.md、pyproject.toml、MANIFEST.in、uv.lock、.gitignore、.github/
```

同一行并列的名称表示同级目录。目录按实际内容建立，不预建空方法或空数据集。`.venv/`、`.deps/`、测试缓存及构建产物保留本机用途。`src/vbl/models/` 是 Python 模型适配代码，根目录 `models/` 是权重入口，`configs/models/` 存放可移植的模型描述。

## 3. 职责与调用方向

```mermaid
flowchart TD
    CLI[正式命令行入口] --> Exp[Experiment]
    Exp --> Data[Dataset]
    Exp --> Reg[Policy 注册与构建]
    Reg --> Fac[方法 Factory]
    Exp --> WF[Workflow]
    Data -->|仅任务输入| WF
    WF --> Task[Task 与 Answer Contract]
    WF -->|PolicyBatch| Fac
    Fac --> Pred[方法私有 Predictor]
    Fac -->|PreparedPolicy| WF
    WF --> Runner[VBL Runner / Runtime]
    Runner -->|PolicyContext| Policy[批次 Policy]
    Policy -->|PolicyDecision| Runner
    Runner --> Backend[Backend]
    WF -->|逐题预测| Eval[Evaluation]
    Data -->|参考答案| Eval
    Exp --> Archive[归档]
    Eval --> Archive
    Tools[离线分析工具] -->|读取| Archive
```

图中箭头表示调用或数据传递。Python 导入还需遵守以下限制。

| 模块 | 对外职责 | 依赖边界 |
|---|---|---|
| VBL | 预算账本、请求生命周期、授权校验、暂停恢复、事件、同步 Runner | 通过可选特征协议支持决策前观测。核心和 Fake 可独立加载，不导入上层方法与重型模型库 |
| Backend / Model Adapter | 执行请求、维护 KV 和采样状态、分词、聊天模板与上下文限制 | 后端按需加载。模型目录由调用方传入 |
| Dataset | 将数据字段映射为带稳定样本键的输入与独立参考答案 | 同一题的输入和标签分别流转。适配器无需了解策略 |
| Task | 定义消息、答案格式、解析与补答指令 | 不访问参考答案，不决定预算 |
| Workflow | 预算规划、生成实际 Prompt IDs、调用 Factory、执行推理、按协议补答、归档逐题输出 | 使用通用 Policy 接口。补答仍独立计费。直接调用时无需实验框架 |
| Policy | 在只读快照上挑选请求、计算配额并返回操作 | 由 VBL 提交操作。调度状态限定在本批，禁止直接操作账本、后端或参考答案 |
| Predictor | 为所属方法定义特征、网络、输出、权重和兼容条件 | 每个方法独立训练、选模和加载。离线提取器只用于训练和对照，线上从生成后端读取状态并调用本方法的预测头 |
| Evaluation | 根据参考答案独立评分，支持从归档重新评分 | 不参与正式推理决策 |
| Experiment | 解析配置和资源、固定题集、构建运行环境、遍历实验矩阵、校验与保存结果 | 依赖公共接口。通用执行器不按方法名分支，不导入 `scripts/`、`tools/`、示例或测试 |
| Tools / Tests | 读取公开接口与归档，完成研究诊断或开发验证 | 可独立移除，不影响正式执行。测试可调用 CLI 做端到端验证，业务函数从包内导入 |

### 3.1 方法注册与生命周期

| 展示名 | 唯一方法 ID | 公开类名 |
|---|---|---|
| Fixed | `fixed` | `FixedPolicy` |
| RoundRobin | `round_robin` | `RoundRobinPolicy` |
| GreedyFinish | `greedy_finish` | `GreedyFinishPolicy` |
| KnapsackFinish | `knapsack_finish` | `KnapsackFinishPolicy` |
| GreedyGain | `greedy_gain` | `GreedyGainPolicy` |
| LiveFinish | `live_finish` | `LiveFinishPolicy` |
| LiveCorrect | `live_correct` | `LiveCorrectPolicy` |
| LiveGain | `live_gain` | `LiveGainPolicy` |

`vbl_policies/registry.py` 按正式 ID 延迟加载所选方法。推理入口提供构建 Factory 的能力，训练入口提供私有准备和拟合能力。Fixed、RoundRobin 无 Predictor，不接受多余的权重参数。训练种子显式记录，避免更改注册顺序改变实验。保留手动控制、直接传 Policy 及批次 Factory 三种接入方式。

- **运行级**。Experiment 为各方法传入已解析的模型信息、推理协议、策略参数和可选权重入口。方法负责校验并构建 Factory，可跨兼容批次复用模型。检查失败应在首次生成前报告字段和原因。
- **批次级**。Workflow 根据 `needs_prompt` 传入实际渲染的 Token IDs。`prepare(PolicyBatch)` 返回 `PreparedPolicy`，携带批次策略、可选的固定配额、前缀需求与预测计数。每批重新绑定 Query ID 并初始化调度状态。
- **决策级**。Runner 将快照与增量事件交给 `decide(context)`，校验并提交返回的 `PolicyDecision`。可选的 `observations(context)` 在决策前声明读取目标。Runner 负责复核快照、提供短期视图和在冲突后重试。统一接口不规定各方法必须返回 CDF，也不假定所有方法只预测一次。

Fixed 在注册顺序上均分总额并依次分配余数，或使用显式逐题配额。每题只授权一次，提前结束的余额回池，后续不再分配。补答的固定配额与直接批量入口共用同一套约束。

### 3.2 观测、预测与采集的边界

[单模型观测](single-model-hidden-state.md)的通用协议在 `vbl/models/features.py`，读取入口在 `vbl/runtime.py`。后端保存待采样向量，Runner 管理临时视图，Workflow 归档配额与实际消耗。预测目标、网络、标签、训练和决策由所属方法决定。

三个初始预测方法通过 `common/initial.py` 校验首轮观测，在线使用后端向量，各自的 `training/encoder.py` 仅用于离线训练与特征对照。三种 Live 方法在 `common/rolling.py` 中申请单模型观测和求解，`common/prefix_states.py` 与 `common/prefix_fit.py` 分别提供离线前缀提取和候选优化循环。各自的 `predictor/` 和 `training/` 决定网络、标签、损失和评价。LiveGain 允许有符号、非单调的规划价值，另外两种方法校验累计分布。详见[实现状态](../policies/README.md)。六种学习方法读取同一份[原始轨迹](../guides/shared-trajectories.md)。`common/initial_data.py` 和 `common/prefix_states.py` 提供私有特征提取函数。LiveCorrect 只解析与评分自然答案。GreedyGain、LiveGain 分别通过 `common/answer_data.py` 准备私有补答及评分。推理必须可以独立于这些离线模块运行。

## 4. GreedyFinish 的代码归属

```text
src/vbl_policies/greedy_finish/
├── __init__.py          # 公开导出
├── config.py            # quantum、capacity 及本方法参数约束
├── factory.py           # 检查运行条件、批量预测、按 query_id 绑定
├── protocol.py          # 生成与预测协议指纹
├── priority.py          # 逐端点累计期望成本，计算最大比值与首片成本
├── policy.py            # 候选、排序、并列裁决、回退和授权计划
├── predictor/
│   ├── model.py         # 本方法的网络定义，训练和推断共用
│   ├── inference.py     # 检查特征和覆盖范围，批量调用预测网络
│   └── checkpoint.py    # 加载、完整性与协议兼容检查
└── training/
    ├── prepare.py       # 共享轨迹选取后的特征、软标签与训练入口
    ├── encoder.py       # 离线提取冻结模型的输入末位状态
    ├── labels.py        # 按题聚合首次 EOS 和右删失标签
    └── trainer.py       # 损失函数、优化、早停、选模与导出
```

**推断路径。** 每批使用一次冻结的 Qwen 模型，在 Prompt 与 Query 的最后一个有效输入位置取归一化后的 1,536 维状态。MLP 依次执行线性层、128 维 GELU、Dropout 和 17 类输出。推断时关闭 Dropout。归一化后累加前 16 类得到 `F(16)…F(256)`，末类保留未完成概率。线上由 vLLM 在同一请求上完成初始观测并保留待采样状态。观测耗时单列，不消耗输出额度。

**调度路径。** 已用 `a` 个 Token 且未结束时，继续 `h` 个 Token 的条件完成概率为 `[F(a+h)−F(a)]/[1−F(a)]`。在池余额及单题剩余空间内，对各候选长度用条件完成概率除以预计实际消耗，取最大值。优先级只用于排序，授权仍受时间片、空槽、余额和单题上限约束。保持现有分箱近似、同分处理与全零时轮转。详细定义见[方法说明](../policies/greedy_finish.md)。本次不调整槽位、不引入 Top-K，也不修改 VBL 适配单个方法。

**训练路径。** Experiment 按[公共配置采集原始轨迹](../guides/shared-trajectories.md)，固定训练、验证题目清单，提供模型、分片执行、随机种子记录和断点恢复。GreedyFinish 决定每题读取的条数、截取长度和标签。当前每题取 20 条，单次上限 256，恰在 256 产生 EOS 属于完成，未产生 EOS 才记右删失。每题聚合为一份 17 类软标签。训练使用 6,000 题，700 道验证题按 ID 排序后分为 400 道选模题与 300 道独立回放题。预留回放题和测试题不参与选模。

通用采集执行器可选择 VBL 固定配额或原生 vLLM 批量采集。记录实际引擎、版本、种子映射和前缀缓存设置，避免混用不兼容分片。两条路径沿用同一输入协议，批处理差异可能导致生成内容不同。正式调度对照仍走 VBL。其他方法可以自行定义分支采样、补答探测与标签生成，通用执行器不强制所有方法使用长度标签。

## 5. 数据集、基础模型与权重管理

### 5.1 默认资源目录

仓库提供配置和微型示例。`data/` 与 `models/` 是用户放置数据集和模型的默认目录，初次克隆时为空。实验通过逻辑 ID 选择配置，配置用相对路径指定文件位置。只需准备当前实验所用的资源。

| 配置 ID | 默认目录 | 内容 |
|---|---|---|
| `gsm8k` | `data/gsm8k/processed/v1/` | 按分区存放的 JSONL 数据 |
| `qwen2.5-1.5b-instruct` | `models/llm/Qwen2.5-1.5B-Instruct/` | 生成模型、配置和分词器 |
| `deepseek-r1-distill-qwen-1.5b` | `models/llm/DeepSeek-R1-Distill-Qwen-1.5B/` | 可选的另一种生成模型 |
| `qwen2.5-math-prm-7b` | `models/prm/Qwen2.5-Math-PRM-7B/` | 可选辅助模型 |

数据集与基础模型作为只读输入。特征、采样轨迹、预测器和实验结果分别写入产物目录和结果目录。输入缺失或摘要不符时，检查所选配置与实际文件，详见[实验指南](../guides/experiments.md)。

### 5.2 数据版本与分区

`configs/datasets/gsm8k.json` 声明适配器、逻辑 ID、版本和数据根目录下的 `gsm8k/processed/v1`。分区清单保存在 `configs/datasets/gsm8k/v1.manifest.json`。清单记录来源 `openai/gsm8k`、子集 `main`、源修订、划分种子 42、处理版本、分区相对文件名、样本数和文件 SHA256。

| 分区 | 相对文件名 | 题数 | 用途 |
|---|---|---:|---|
| train | `train.jsonl` | 6,000 | 各方法使用相同的训练题集 |
| validation | `validation.jsonl` | 700 | 按 ID 排序，400 题选模、300 题独立回放 |
| development | `calibration.jsonl` | 64 | 文件前 64 题，开发验收 |
| calibration | `calibration.jsonl` | 709 | 跳过前 64 题，独立校准 |
| test | `test.jsonl` | 1,319 | 正式对照，禁止流入训练和选模 |

加载器只请求当前阶段所需分区。禁止从测试文件父目录推断训练文件。只有测试集的数据集可独立运行评估。改变清洗、字段、ID、顺序或划分时登记新版本，保留原实验需要的旧版本。样本身份保留数据集、分区、样本 ID。跨方法核对实际训练题集与划分，区分原始文件摘要和规范化题集指纹。演示配置显式使用 demo ID，微型样例继续保留在 `examples/data/`。

### 5.3 根目录与配置解析

| 资源键 | 默认位置 | 环境变量 |
|---|---|---|
| `data_root` | `data/` | `VBL_DATA_ROOT` |
| `model_root` | `models/` | `VBL_MODEL_ROOT` |
| `artifact_root` | `artifacts/` | `VBL_ARTIFACT_ROOT` |
| `result_root` | `results/` | `VBL_RESULT_ROOT` |
| `log_root` | `logs/` | `VBL_LOG_ROOT` |
| `cache_root` | `.cache/` | `VBL_CACHE_ROOT` |

优先级从高到低依次为显式命令行根路径、环境变量、`configs/paths.local.json` 和项目默认值。根目录为相对路径时相对于项目根解析，组件路径相对于对应资源根解析，清单内的文件名相对于清单声明的资源目录解析。组件相对路径中不允许出现 `..`。已有示例中的单模型参数属于直接使用模式，不覆盖正式对照矩阵中的模型选择。

以 Qwen 为例，实验选 `qwen2.5-1.5b-instruct`，模型配置指定 `llm/Qwen2.5-1.5B-Instruct`，解析器将它与 `model_root` 拼接得到模型目录。一次解析所得的模型、分词器、模板信息同时传给生成后端和对应的特征编码器。实际路径仅记录在本机运行清单中。内容与推理协议身份不包括绝对路径、缓存位置、输出目录。

### 5.4 可复用训练产物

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

加载时校验方法所有者、模型与分词器文件指纹、模板、特征位置、权重摘要、采样协议和预测覆盖范围。模型迁址不触发重训。在兼容协议下，单题上限小于等于 256、平均预算改变或时间片改变均可复用当前权重。超出覆盖范围、权重损坏或基础模型不匹配时预检失败。正式入口要求训练和评估数据集标识与版本匹配。

## 6. 实验定义、必要依赖与归档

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
