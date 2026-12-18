# 动态预算策略操作指南

[方法目录](../policies/README.md) · [架构设计](../architecture/policies.md) · [算法开发与公平对比规范](algorithm-development.md)

## 正式入口

`FixedPolicy`、`run_fixed` 和 `fixed` 是固定配额方法的唯一接口。八个方法的标识及代码见[方法目录](../policies/README.md)。采集、训练、运行、恢复和汇总见[实验指南](experiments.md)。

## 1. 先看一次轮转

在仓库根目录执行 `PYTHONPATH=src .venv/bin/python examples/13_round_robin.py`。示例使用 Fake 后端，CPU 即可运行。两题共享 256 个推理 Token，第一题输出 50 后结束。Fixed 留下 78 个未分配 Token，RoundRobin 让第二题继续到 206。

Python 应用以批次工厂接入 [ReasoningWorkflow](task-workflow.md)。在已有的 Runtime、适配器、任务和输入上使用以下调用。

```python
from vbl_policies import build_factory
from vbl_workflows import AnswerBudget, ReasoningWorkflow

factory = build_factory("round_robin", quantum=16, capacity=32)
flow = ReasoningWorkflow(
    runtime, adapter, task,
    reasoning_policy_factory=factory,
    answer_budget=AnswerBudget.guaranteed(16),
    finalize_on_policy_finish=True,
)
result = flow.run(inputs, reasoning_budget=128 * len(inputs), reasoning_hard_cap=256)
print(result.reasoning.method_id, result.reasoning.diagnostics)
```

工厂为每批创建独立策略。直接操作 Runner 时仍可传入 `FixedPolicy`、`RoundRobinPolicy` 或自行实现的 `Policy`。使用 `reasoning_policy=` 时由调用者管理对象的生命周期，不同时传工厂。

## 特征与预算控制

内置方法当前使用的特征见[方法目录](../policies/README.md#当前特征路径)。`track_prefixes` 累计输出 IDs。若需要在授权前或续额时读取模型向量，可在自定义策略中声明 `observations(context)`，按[后端指南](backend.md#5-在同一请求上读取隐藏状态)启用 vLLM V1。切换 Model Runner 不会自动迁移现有方法或旧权重。

## 方法配置

`configs/policies/<method>.json` 定义调度参数。实验中的 `methods` 可通过 `options` 按方法覆盖参数。学习型策略要提供 `predictor_version`，不传其他方法的权重。GreedyFinish、KnapsackFinish 和 [GreedyGain](../policies/greedy_gain.md) 从同一生成后端读取初始状态，使用各自独立的预测头。[LiveFinish](../policies/live_finish.md)、[LiveCorrect](../policies/live_correct.md) 和 [LiveGain](../policies/live_gain.md) 使用生成后端提供的当前隐藏状态，所需版本为 `study-1`。LiveCorrect 和 LiveGain 默认每轮最多给 8 题各 16 Token。

以 GreedyGain 为例，在 `experiments/gsm8k/qwen2.5-1.5b-instruct/` 中用 `collect.json` 采集一次，再用 `greedy_gain/train.json` 训练，最后用 `greedy_gain/run.json` 执行对照。已有兼容原始版本时可直接训练其他方法。完整命令和版本选择见[共享轨迹指南](shared-trajectories.md)。
