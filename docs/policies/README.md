# v03 预算分配方法

[架构说明](../architecture/policies.md) · [现有 Policy 开发接口](../guides/policy.md) · [算法开发与公平对比规范](../guides/algorithm-development.md)

八种方法使用同一推理工作流。正式评价需自行准备匹配的预测权重。

| 方法 | 中文名 | 方法标识 | 决策依据 |
|---|---|---|---|
| [Fixed](fixed.md) | 固定分配 | `fixed` | 均分或显式配额，一次发放 |
| [RoundRobin](round_robin.md) | 轮转分配 | `round_robin` | 轮流给最久未获授权的请求续额 |
| [GreedyFinish](greedy_finish.md) | 贪心完成 | `greedy_finish` | 条件完成概率与期望成本之比 |
| [KnapsackFinish](knapsack_finish.md) | 背包完成 | `knapsack_finish` | 开局用多选背包确定整批固定配额，余额不再发放 |
| [LiveFinish](live_finish.md) | 动态完成优先 | `live_finish` | 每轮从最新前缀估计自然完成概率 |
| [LiveCorrect](live_correct.md) | 动态正确优先 | `live_correct` | 每轮估计自然结束且答对的联合概率 |
| [GreedyGain](greedy_gain.md) | 贪心增益 | `greedy_gain` | 按跨窗口单位 Token 的最终答对概率净增量分配 |
| [LiveGain](live_gain.md) | 动态增益 | `live_gain` | 每轮比较继续推理和立即作答的预期收益 |

`Live` 表示每轮用当前推理前缀重新预测。GreedyFinish 只在开局预测，随后按消耗动态续额。KnapsackFinish 和 GreedyGain 在生成前一次确定配额。

### 当前特征路径

- GreedyFinish、KnapsackFinish 和 GreedyGain 在注册后、发出首个推理 Token 前，按批从同一个生成后端读取初始状态。各自的预测头独立训练和加载。GreedyFinish 缓存分布并动态续额，另外两种方法一次确定完整配额。
- 三种 Live 方法通过 `observations(context)` 读取初始状态和已变化的边界，按本批前缀长度缓存完整曲线。LiveFinish 和 LiveCorrect 使用累计概率，LiveGain 从当前和未来各个端点正确率计算相对立即作答的净收益，允许负值与非单调曲线。

## 训练边界

Predictor 由 Policy 开发者结合具体基础模型设计和训练。各方法说明分别记录已确认的设计、当前运行版本和待定参数。GSM8K 分别配置原始采样、预测和实验上限，详见[双模型表](../guides/add-model.md)。平均预算单独配置。见 [GreedyFinish 的预测器设计](greedy_finish.md#4-predictor-设计)与[策略操作指南](../guides/policy.md)。

Fixed、RoundRobin 不训练预测器。六种学习方法共享[原始推理轨迹](../guides/shared-trajectories.md)，分别选择条数和长度，独立提取特征、生成标签、准备所需补答并训练预测器。方法的训练目录只提供数据准备、训练与选模接口。

## 预测网格与输出维度

令 M = H / W。H 是训练覆盖上限，W 是预测间隔。训练配置要求两者整除。运行时调度参数见[策略指南](../guides/policy.md#预测与调度粒度)。单题推理上限和平均实验预算均不参与预测头维度计算。

| 方法 | 输出维度 | Qwen 512 / 16 | DeepSeek 2048 / 32 | 教学算例 256 / 16 |
|---|---|---:|---:|---:|
| GreedyFinish、KnapsackFinish | M + 1 | 33 | 65 | 17 |
| GreedyGain、LiveGain | M + 1 | 33 | 65 | 17 |
| LiveFinish | M | 32 | 64 | 16 |
| LiveCorrect | 2M + 1 | 65 | 129 | 33 |

例如 H = 64、W = 16 时，M = 4。两个初始 Finish 预测头对应四个结束区间与一个未结束类别，两个 Gain 头覆盖零预算和四个后续端点。LiveFinish 估计四个条件概率，LiveCorrect 还要输出四个合规概率和一个条件正确率。相同维度不代表预测含义或权重可互换。

## 训练与接入

1. 按[后端指南](../guides/backend.md)和[模型配置](../guides/add-model.md)准备资源。Fixed 与 RoundRobin 可直接运行。
2. 学习型方法按[试采与私有训练](../guides/shared-trajectories.md#2-小规模试采和试训)准备本模型的原始库，再分别训练选定方法。只共享原始轨迹。模型或协议变更时按[兼容性指南](../guides/model-compatibility.md)核对指纹。
3. 第 7 章提供各方法的入口。预览只展开矩阵，实际预检、开发运行及重评分见[实验指南](../guides/experiments.md)。正式权重不能用试训版本替代。

直接使用 Python 时，以下示例假定本地已有 Qwen 的 GreedyFinish 发布权重。切换方法时同步修改方法 ID、模型目录和调度参数。调用方负责确保模板、采样及任务与训练协议一致。

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

method = "greedy_finish"
model = Path("models/llm/Qwen2.5-1.5B-Instruct")
root = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct")
factory = build_factory(
    method, checkpoint=root / method / "final-1/predictor.json",
    model_sha256=fingerprint(model_files(model)), quantum=16, capacity=32,
)
```

将工厂作为 `reasoning_policy_factory` 交给 [ReasoningWorkflow](../guides/policy.md#在-workflow-中切换方法)。仅向支持对应参数的方法传递 quantum 和 capacity。

## 每个方法的交付约定

每种方法在 `docs/policies/<method_id>.md` 维护一份说明。以 [GreedyFinish](greedy_finish.md) 为样板，按下列顺序组织。Fixed、RoundRobin 等无需预测器的方法省略第 4、5 章。方法页描述当前实现，未实现的建议单独标明。方法页链接相关实验报告或验收记录，原始运行数据留在结果目录。

| 章节 | 必须讲清的问题 |
|---|---|
| 1. 方法概述 | 为什么采用该方法，核心思想、属性和来源是什么？ |
| 2. 问题定义与优化目标 | 符号、预算约束、完成与正确的判定口径是什么？ |
| 3. 预算分配算法 | 如何从输入算出分数或方案，实际如何授权？给出伪代码、并列规则、回退逻辑和复杂度。 |
| 4. Predictor 设计 | 预测目标、特征位置与维度、网络结构、输出语义、预测时机和缓存方式是什么？ |
| 5. Predictor 训练 | 如何划分数据、采集轨迹、构造标签、计算损失、设定超参数、验证与选模？ |
| 6. 完整计算示例 | 用可复算的小批次逐轮列出决策依据、授权、消耗与余额，并用真实策略代码核对。 |
| 7. 代码结构与使用方法 | 给出代码职责、配置、已验证示例、训练与推断入口、预期输出及权重兼容边界。 |
| 8. 实验验证与局限性 | 哪些结论有测量支持，成本和局限是什么，还有什么未验证？链接对应报告。 |
