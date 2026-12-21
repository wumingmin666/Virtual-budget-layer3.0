# v03 文档导航

[项目首页](../README.md) · [架构与资源布局](architecture/overview.md)

| 目标 | 入口 |
|---|---|
| 理解模型配置与复用规则 | [模型接入与实验配置完善](architecture/model-onboarding.md) |
| 添加模型、配置上限并验证八种方法 | [接入本地模型](guides/add-model.md) |
| 检查模型与隐藏状态能力 | [模型兼容性与验收](guides/model-compatibility.md) |
| 准备原始数据与正式实验手册 | [重建 GSM8K](guides/gsm8k.md) · [MATH-500 (Qwen3-8B) 正式实验手册](guides/math500.md) |
| 贡献代码与引用 | [贡献指南](../CONTRIBUTING.md) · [引用信息](../CITATION.cff) |
| 验证网站和发布包 | [GitHub Pages 与 Releases](guides/publishing.md) |
| 第一次写策略 | [从零开发一个VBL预算分配算法](guides/first-policy.md) |
| 从空目录核验实验环境 | [全新实验验收清单](guides/experiments.md#新环境验收) |
| 开发新算法、审核修改范围与公平对比 | [算法开发与公平对比规范](guides/algorithm-development.md) · [自动检查](../tests/experiments/test_policy_contract.py) |
| 放置数据集和模型、训练、运行、恢复和重评分 | [实验指南](guides/experiments.md) |
| 手动控制、固定分配、观察事件 | [运行指南](guides/runtime.md) · [API 参考](api/reference.md) |
| 选择推理引擎或更换数据格式 | [后端](guides/backend.md) · [扩展](guides/extension.md) |
| 使用 Prompt、答案协议及补答 | [Task 与 Workflow](guides/task-workflow.md) |
| 选择或开发算法 | [方法目录](policies/README.md) · [开发指南](guides/policy.md) |
| 理解分层 | [总览](architecture/overview.md) · [核心](architecture/runtime.md) · [策略](architecture/policies.md) · [工作流](architecture/task-workflow.md) |
| 单模型观测 | [Hidden State 与预算边界](architecture/single-model-hidden-state.md) |
| 采集一次原始轨迹并试训六种学习方法 | [共享轨迹使用指南](guides/shared-trajectories.md) · [架构与数据协议](architecture/shared-raw-trajectories.md) |

[交互式指南](developer-site/dist/index.html) · [导出说明](developer-site/README.md)
