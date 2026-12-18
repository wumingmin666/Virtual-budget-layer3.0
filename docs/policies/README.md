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
- 三种 Live 方法通过 `observations(context)` 读取初始状态和已变化的边界，按本批前缀长度缓存完整曲线。LiveFinish 和 LiveCorrect 使用累计概率，LiveGain 从 17 个端点正确率计算相对立即作答的净收益，允许负值与非单调曲线。

## 训练边界

Predictor 由 Policy 开发者结合具体基础模型设计和训练。各方法说明分别记录已确认的设计、当前运行版本和待定参数。GSM8K 暂时统一使用 **256 Token 的训练采样上限和实验单题推理上限**。平均预算单独配置。见 [GreedyFinish 的预测器设计](greedy_finish.md#4-predictor-设计)与[策略操作指南](../guides/dynamic.md)。

Fixed、RoundRobin 不训练预测器。六种学习方法共享[原始推理轨迹](../guides/shared-trajectories.md)，分别选择条数和长度，独立提取特征、生成标签、准备所需补答并训练预测器。方法的训练目录只提供数据准备、训练与选模接口。

## 每个方法的交付约定

每种方法在 `docs/policies/<method_id>.md` 维护一份说明。以 [GreedyFinish](greedy_finish.md) 为样板，按下列顺序组织。Fixed、RoundRobin 等无需预测器的方法省略第 4、5 章。方法页描述当前实现，未实现的建议单独标明。实验数据和工程验证分别放入 `docs/reports/` 与 `docs/validation/`。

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
