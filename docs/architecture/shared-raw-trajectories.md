# VBL v03 共享原始轨迹架构

六种学习型方法共用一次基础生成。采集、训练、回放和部署的可执行命令集中在[共享轨迹使用指南](../guides/shared-trajectories.md)。数据选择、额外计算和权重的报告要求见[算法开发与公平对比规范](../guides/algorithm-development.md)。

## 1. 设计目标与边界

同一数据集、模型和生成协议下，Experiment 采集一次完整的原始推理轨迹。各方法只读选取所需的题目和生成记录，自行提取 Hidden States、执行补答、评分、构造标签、训练并发布 Predictor。方法间可以复用无状态函数，**跨方法共享的数据产物仅限原始轨迹**。

以 GSM8K 和 Qwen2.5-1.5B-Instruct 为例，训练 6,000 题、验证 700 题，每题生成 20 次，最多生成 256 个 Token。六个方法都使用这批数据时，基础生成量由 804,000 条降为 134,000 条，减少约 83.3%。这只计算基础轨迹条数。两种 Gain 方法分别补答，三个 Live 方法分别提取前缀特征，GPU 总耗时需另行测量。

```mermaid
flowchart TD
    A[题目输入、任务模板、模型、采样配置] --> B[Experiment 采集与校验]
    B --> C[(只读原始轨迹版本)]
    C --> D[按方法声明选择轨迹与裁剪长度]
    D --> E[GreedyFinish 私有准备]
    D --> F[LiveGain 私有准备]
    D --> G[其他方法各自准备]
    R[训练或验证参考答案] -->|只供评分| F
    E --> H[GreedyFinish 特征、标签与权重]
    F --> I[LiveGain 补答、评分、特征、标签与权重]
    G --> J[各方法独立产物]
```

VBL Core、预算账本、单模型在线观测、调度规则和后端补丁沿用现有接口。Fixed 与 RoundRobin 不需要训练数据。正式推理只依赖正常的运行资源和相应的 Predictor 发布目录。

## 2. 配置归属和使用方式

下表中 `<exp>` 指 `experiments/gsm8k/qwen2.5-1.5b-instruct`。

| 文件 | 归属与内容 |
|---|---|
| `configs/datasets/gsm8k.json`、`configs/datasets/gsm8k/v1.manifest.json` | 数据来源、分区、样本数、文件摘要和正式训练题集身份 |
| `configs/models/*.json`、`configs/backends/*.json` | 基础模型、精度、上下文长度与引擎资源 |
| `configs/tasks/numeric.json` | 输入模板和系统提示词策略影响采集。补答指令、答案解析规则只影响使用它们的衍生步骤 |
| `configs/sampling/reasoning.json` | 基础生成的温度、Top-p、EOS 行为，公共采集与正式推理使用同一份定义 |
| `configs/workflows/reasoning.json` | 引用生成配置，继续管理正式推理上限、补答预算、补答方式和采样参数 |
| `<exp>/base.json` | 选定数据、模型、后端、Task 和 Workflow。实验预算档位、测试种子、记录粒度不参与原始采样 |
| `<exp>/collect.json` | 指定共享轨迹版本、采集题数、每题生成次数、采集上限、根种子和引擎 |
| `<exp>/<method>/train.json` | 指定读取哪个轨迹版本、使用哪份方法配置、发布哪个权重版本 |
| `configs/predictors/<method>/<model>.json` | 方法使用的轨迹数和长度、预测间隔、特征、网络和训练参数 |
| `configs/policies/<method>.json`、`<exp>/<method>/run.json`、`<exp>/main.json` | 调度参数、权重引用与正式对比，不触发离线采集 |

采集命令 `--version` 命名原始库。训练命令的 `--source-version` 选择原始库，`--version` 命名预测器。运行配置中的 `predictor_version` 只选择已发布的预测器。三个步骤分别解析配置，防止混淆来源与训练输出。

公共库声明容量，方法声明需求。`collection.samples_per_question` 与 `collection.hard_cap` 限定每题采样次数和生成长度。`data.draws_per_question` 与 `data.hard_cap` 决定该方法使用的前 N 条记录和截断位置。训练参数不再控制基础生成。训练时可以通过 `--auto-collect` 显式请求补建缺失的库，公共配置须匹配来源版本。已发布的库不可改写。

## 3. 存储和原始数据协议

### 3.1 目录

复用当前根目录优先级，依次为 `--artifact-root`、`VBL_ARTIFACT_ROOT`、`configs/paths.local.json` 的 `artifact_root`、项目默认的 `artifacts/`。物理路径不进入内容摘要。

```text
artifacts/
├── trajectories/gsm8k/qwen2.5-1.5b-instruct/
│   ├── .raw-v1.pending/                # 采集中，私有分片和进度
│   ├── raw-v1/                         # 校验后只读发布
│   │   ├── manifest.json
│   │   ├── collection_config.json
│   │   ├── train.jsonl
│   │   └── validation.jsonl
│   └── raw-v2/                         # 扩容示例
│       ├── manifest.json
│       ├── collection_config.json
│       ├── train.delta.jsonl
│       └── validation.delta.jsonl
├── features/<dataset>/<model>/<method>/<raw_version>/<feature_id>/
├── derived/<dataset>/<model>/<method>/<raw_version>/<derivation_id>/
└── predictors/<dataset>/<model>/<method>/<predictor_version>/
```

只有采集模块可写 `trajectories/`。方法只能写各自名下的目录。私有缓存按输入和计算规则的摘要定位，支持同一方法多次训练。补答等昂贵的中间结果按分片持久化，廉价的标签可在内存中生成。正式数据保存在持久目录，不纳入 Git 或发行包。

### 3.2 每题一行

每个分区的 JSONL 按题目顺序保存，同一道题的 Prompt 只保存一次。以下是缩小到 2 次生成、上限 3 的格式示意，数字为示例 Token ID，假设 99 为 EOS，省略可选文本。

```json
{
  "sample_id": "example-001",
  "split": "train",
  "prompt": {"token_ids": [11, 12, 13], "length": 3},
  "draws": [
    {"draw_id": 0, "seed": 18753, "token_ids": [21, 99], "length": 2, "eos": true, "finish_reason": "eos"},
    {"draw_id": 1, "seed": 67582, "token_ids": [51, 52, 53], "length": 3, "eos": false, "finish_reason": "hard_cap"}
  ]
}
```

- 每条记录由轨迹版本、分区、题目 ID 和 `draw_id` 定位。私有产物另存来源清单摘要，防止同名版本被替换。
- Prompt 保存聊天模板渲染后的完整 Token IDs。输出保留实际生成的全部 Token IDs，包括引擎返回的终止 Token。`save_text=true` 时另存 `prompt.text` 和 `draws[].text`。回放以 IDs 为准，禁止重新编码展示文本来恢复前缀。
- 长度等于输出 ID 数。观测到终止 Token 时，包括恰在上限位置结束，按 EOS 记录。无 EOS 且刚好达到上限时才记为截尾。异常中止、短缺、EOS 后仍有 Token 或结束原因矛盾均不能发布。
- 原始记录不含参考答案、模型答案解析结果、评分、补答、Hidden States、训练标签或方法名。需要评分的方法通过分区和题目 ID 关联参考答案，只有评分器接收标准答案。

### 3.3 清单、种子与断点恢复

`collection_config.json` 保存展开后的采集配置。`manifest.json` 记录以下信息。

| 分组 | 必要字段 |
|---|---|
| 版本与来源 | 格式版本、轨迹版本、正式或试采标记、父版本和父清单摘要（如有） |
| 输入身份 | 数据集及版本、分区、题目 ID 和实际输入摘要、渲染后的 Prompt IDs 摘要、模型权重、Tokenizer、聊天模板与精度 |
| 生成协议 | 实际采样参数、EOS 集合、上限、每题生成数、根种子、逐条种子算法版本 |
| 执行环境 | 引擎、后端和补丁版本、实际批大小、并发、上下文限制、缓存设置和耗时 |
| 完整性与成本 | 分区文件摘要、采集配置摘要、题数、轨迹数、Token 总量、EOS 和截尾数量、分片覆盖范围 |

种子由 `sha256-json-63-v1` 对根种子、数据集 ID 和版本、分区、题目 ID 和 `draw_id` 的规范序列求摘要，映射到两个引擎支持的非负整数范围。固定算法、编码和取位规则，采集前检查重复。批大小、题序、版本名及计划生成总数不参与映射。请求 ID 独立于种子。跨后端或执行环境不承诺逐 Token 可复现，共享的依据是同一份已发布记录。

[共享轨迹发布器](../../src/vbl_experiments/trajectories/storage.py)在同一文件系统的待发布目录逐片提交。只允许一个写入者。重启时核对采集参数、执行环境、题目 ID、编号、种子和摘要，仅续采未完成分片。已完成分片损坏时停止并定位问题。完成全量校验后原子发布，读取端拒绝未发布目录或摘要不符的文件。同名已发布版本禁止覆盖。

### 3.4 扩容与裁剪

**增加每题采样数。** 从 20 条扩到 30 条时，显式指定父版本 `raw-v1` 并发布子版本 `raw-v2`。父子必须有相同题集、Prompt、模型、生成条件、根种子、引擎协议和上限。增量文件每题只写 `sample_id`、`split` 与编号 20～29 的十条新记录，共新增 67,000 条。读取器核验父清单与分片，按题目及编号合并，拒绝循环引用、缺号和重号。子版本依赖父版本，归档时一并保留，删除前检查引用。父版本及已发布权重保持可追溯。

**减少方法观察长度。** 设原长度为 L、方法上限为 H。方法只能得到前 `min(L,H)` 个输出 Token，新 EOS 标志为 `原 eos 且 L ≤ H`。同步更新结束原因，丢弃越界的展示文本，按需从裁剪后的 IDs 解码，绝不暴露未来的答案或完整长度。

| 原记录 | 取 H = 128 后 | 解释 |
|---|---|---|
| 长度 80，有 EOS | 80，有 EOS | 自然结束 |
| 长度 128，有 EOS | 128，有 EOS | 边界 EOS 仍有效 |
| 长度 180，有 EOS | 128，无 EOS | 观察范围内未结束 |
| 长度 256，无 EOS | 128，无 EOS | 仍为截尾 |

**增加原始上限。** 需要独立采集新版本。只凭旧 Token IDs 无法完整还原原采样器的随机状态。后续若引入续生成，应单独规定随机状态及可复现性。

## 4. 按需准备、训练与复用

### 4.1 接口与调用方向

| 位置 | 职责 |
|---|---|
| `src/vbl_experiments/trajectories/` | `runner.py` 接收命令，`config.py` 解析采集配置，`schema.py` 定义、校验和裁剪记录，`identity.py` 管摘要与种子，`collector.py` 与 `native.py` 负责生成，`storage.py` 和 `reader.py` 负责发布、来源校验及只读选择 |
| `src/vbl_experiments/training/` | `runner.py` 解析训练入口，`preparation.py` 校验来源、组织按需准备、管理私有缓存与权重发布、记录成本。`answers.py` 提供答案服务，`derivations.py` 管理私有分片 |
| `src/vbl_policies/<method>/training/` | `preparation_spec(cfg, params)` 声明方法协议，`prepare(view, context, params)` 自行提取特征、生成监督数据，`fit_prepared(target, prepared, meta, params)` 训练并选模。由方法声明依赖和各步骤的版本 |
| `src/vbl_policies/common/` | 可复用长度分桶、前缀提取、补答和评分辅助函数。函数接收当前方法的上下文，不能自行搜索其他方法的缓存 |
| `src/vbl_workflows/` | 为离线补答提供从已保存 Token 前缀恢复输入的通用能力，复用已有答案选择和补答规则 |

传给方法的 `view` 是已校验、已裁剪的只读记录迭代器。通过普通数据对象或协议传递，避免方法反向导入 Experiment 编排代码。上下文按需提供模型、评分服务及当前方法的输出目录。缓存命中时跳过对应的模型加载。正式推理路径不导入离线训练模块。

### 4.2 复用判断

先核对来源版本、文件摘要、题目和生成协议，再选取每题前 N 条并投影到方法上限。各方法按实际依赖分别计算特征、补答、评分和标签的缓存摘要。摘要包含方法 ID、输入内容摘要、有效参数及相应处理逻辑版本。每份缓存保存来源和文件校验值。先查当前方法目录，缺失时按需计算，发现损坏时明确报错。

| 变化 | 共享原始轨迹 | 方法内部的处理 |
|---|---|---|
| 更换模型、渲染后的 Prompt、生成分布、EOS 定义或根种子 | 新采集版本 | 按新来源准备特征和标签 |
| 增加每题生成数，其他条件一致 | 追加到新版本 | 固定前 N 条的既有实验仍可引用原版本 |
| 方法减少使用条数或缩短上限 | 读取子集或前缀 | 按新视图重建目标，复用完全匹配的观测点 |
| 窗口由 16 改为 32 | 复用 | 匹配的初始特征仍有效，重新选择前缀和构造标签 |
| 只改补答指令或补答预算 | 复用 | 两个 Gain 方法各自刷新补答及依赖标签 |
| 只改评分规则 | 复用 | 有保存原答案的相关方法重新评分，否则只重建缺少的私有作答数据 |
| 只改学习率或网络宽度 | 复用 | 同方法复用已准备数据，重新训练新权重 |
| 只改调度 K、Q 或预测覆盖范围内的实验预算 | 复用 | 仅影响调度时使用原发布权重 |

不同方法即使输入和参数一致，也不能直接命中彼此的私有缓存。参考答案版本、解析规则和评分规则纳入相应衍生步骤的校验。正式训练仍需核验冻结数据清单。原始轨迹可读不代表训练产物自动符合正式发布条件。

### 4.3 选模、回放与部署

训练按稳定的题目 ID 排序验证集，前 `max(1, floor(4n/7))` 题选模，剩余题独立回放。正式 GSM8K 的 700 题分成 400 和 300 题。训练和选模阶段只向方法提供训练题和选模题。各方法如何从这些记录构造监督信号，见[六种方法的准备步骤](../guides/shared-trajectories.md#21-在同一份库上训练其余五种方法)。

[回放工具](../../tools/policies/shared_replay.py)核验预测器发布清单、方法归属、来源版本和摘要、模型、任务协议及验证分区，再按需为留出题准备该方法的特征和标签。回放与诊断的样本数取自实际选择和分区。正式运行校验预测器发布目录和训练身份，无需读取轨迹或离线缓存。试采标记随权重发布，不能用于正式测试。

## 5. 迁移结果与维护边界

| 阶段 | 已落实的职责 | 主要检查 |
|---|---|---|
| P0～P2 | 公共配置、稳定种子、完整 Token 记录、发布与读取 | [分片恢复、增量链、裁剪和完整性](../../tests/experiments/test_shared_trajectories.py) |
| P3～P4 | GreedyFinish 及其余五种方法接入私有准备和拟合 | [恢复前缀、补答复用、独立评分和方法隔离](../../tests/experiments/test_private_trajectories.py) |
| P5 | 统一入口、配置、回放和文档，停用方法级采集 | [方法约束](../../tests/experiments/test_policy_contract.py)、[部署检查](../../tests/experiments/test_study.py)和旧格式拒绝测试 |

新增方法沿用公共读取接口，自己决定特征、标签、目标函数和预测器。若方法需要干预生成、从中途重新采样或改变输入分布，应建立独立的生成协议，披露新增成本，避免混入同一版本。普通算法开发无需修改 VBL 预算账本、生成后端或其他方法。
