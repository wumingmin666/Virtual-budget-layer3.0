# Task 与 Workflow 使用指南

从项目根目录运行。前两节只需 Python 3.10+ 和标准库。已有 GPU 环境时可直接使用 `.venv/bin/python`，无需重新同步环境。

## 1. 先跑一个可核账的批次

```bash
export PYTHONPATH=src
python3 examples/10_numeric_workflow.py --output results/my-first-run --events
python3 examples/11_staged_workflow.py
python3 examples/12_rescore.py results/my-first-run --strict --output results/my-first-strict
```

输出目录必须是新路径。重复实验时换一个名字，已有预测与评分不会被覆盖。

1. [批量示例](../../examples/10_numeric_workflow.py) 用 Fake 的预设输出演示两道题。第一条直接生成 `\boxed{56}`，第二条在 EOS 时缺少答案，补答生成 `120`。总额度 64，其中推理 32、补答 32，实际消耗 23。脚本的正确率只用于检查流程。
2. [分阶段示例](../../examples/11_staged_workflow.py) 显式分配推理额度 12 和 4，共享补答预算 5，单题补答最多 4。只有 `demo-2` 进入补答，总消耗 17、剩余 4。
3. [离线重评](../../examples/12_rescore.py) 重新读取预测和原数据，严格比较规范化数值。在没有 PyTorch、Transformers 和 vLLM 的环境也能运行。

Fake 的 `ScriptedModelAdapter` 按样本 ID 接收预设文本或 `FakeRequest`，每个字符算一个测试 Token。示例预置两个 demo ID。自定义演练请提供自己的脚本映射，真实数据推理请选 Transformers 或 vLLM。

## 2. 在 Python 中使用

下面是可独立运行的最小示例。Task 和 Workflow 只接收生成需要的输入。评分时再单独提供参考答案。

```python
from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_datasets import GSM8KAdapter
from vbl_evaluation import Evaluator
from vbl_tasks import NumericTask
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter

source = GSM8KAdapter("examples/data/gsm8k_sample.jsonl", dataset_id="demo-v1")
batch = next(source.iter_batches(batch_size=2))
model = ScriptedModelAdapter(
    reasoning={"demo-1": r"\boxed{56}", "demo-2": "unfinished"},
    answers={"demo-2": "120"},
)
with VBLRuntime(FakeBackend()) as runtime:
    workflow = ReasoningWorkflow(
        runtime, model, NumericTask.boxed(),
        answer_budget=AnswerBudget.guaranteed(max_tokens=16),
    )
    result = workflow.run(batch.inputs, total_budget=64, reasoning_hard_cap=64)

for p in result.predictions:
    print(p.sample_id, p.reasoning.reason.value, p.answer_source, p.final_answer.canonical)
report = Evaluator().evaluate(
    result.predictions, batch.references, total_budget=result.plan.total_budget
)
assert report.accuracy == 1.0
assert result.total_output_tokens == 23
print(result.summary)
```

`WorkflowResult` 保存归档后的结果和只读池快照。Workflow 在每个阶段结束时释放该池，Runtime 由调用方持有，可循环处理多个批次。对于无标签数据，可直接使用 `result.predictions`。

### 手动驱动阶段

在上例的 Runtime 上下文中，把 `workflow.run(...)` 那一行替换为下面几行并保留缩进。每次调用 `run_reasoning` 都会实际发起一批新推理。

```python
plan = workflow.plan_budget(batch.inputs, total_budget=64, reasoning_hard_cap=64)
first = workflow.run_reasoning(batch.inputs, plan)
candidates = workflow.select_candidates(first)
print(candidates.ids, plan.allocations(candidates.ids))
answers = workflow.run_finalization(candidates, plan)
result = workflow.combine(first, answers)
```

必须使用同一批次的计划和阶段结果。候选列表不能添加已经给出合法答案的题。一个推理结果最多进入一次补答。需要逐 Token 暂停、续额或自行处理等待时，使用[手动控制和 Runner](runtime.md)。

## 3. 选择数据和任务

| 文件 | 控制内容 |
|---|---|
| [GSM8K 配置](../../configs/datasets/gsm8k-demo.json) | 本地预处理行和原始行的映射、split、数据版本 |
| [MATH-500 配置](../../configs/datasets/math500.json) | MATH-500（`v1`）五分区映射与 SHA-256 清单 |
| [自定义数据配置](../../configs/datasets/custom.json) | JSONL 字段名到统一输入、标签的映射 |
| [数值任务配置](../../configs/tasks/numeric.json) / [numeric_final](../../configs/tasks/numeric_final.json) | 数值题 Prompt 模板、系统消息策略、自然答案格式和补答指令 |
| [数学符号任务配置](../../configs/tasks/math_boxed.json) | MATH-500 `\boxed{...}` 提示与 `math_boxed@1` 契约 |
| [工作流配置](../../configs/workflows/fixed.json) / [math_reasoning](../../configs/workflows/math_reasoning.json) | 批大小、每题预算、硬上限、补答模式、两阶段采样 |
| [评分配置](../../configs/evaluation/numeric.json) / [math](../../configs/evaluation/math.json) | 数值容差评分或 `math_equivalence`（`math_verify` + `sympy`）符号等价评分 |

```bash
PYTHONPATH=src python3 examples/10_numeric_workflow.py \
  --dataset configs/datasets/custom.json --batch-size 1 --output results/custom-run
```

使用自己的 JSONL 时，复制数据配置，修改 `path` 和 `dataset_id`。示例把相对数据路径解析到项目根目录。`--data` 覆盖路径时默认以文件名去掉扩展名作为 ID。需要跨机器或跨版本比较时，建议在配置文件中显式指定版本，并保留文件 SHA-256。

```json
{
  "format": "jsonl",
  "path": "data/tasks.jsonl",
  "dataset_id": "shop-math-v2",
  "split": "test",
  "id_field": "uid",
  "input_fields": {"question": "problem_text"},
  "answer_field": "target",
  "solution_field": "explanation"
}
```

- 只把允许模型使用的字段加入 `input_fields`。ID 在整个 split 内唯一。题目是非空字符串。缺标签可以推理，标签为 0 是合法数值。
- 预处理 GSM8K 读取 `question`、`problem_id`、`gold_answer`，保留可选的 `answer_text`。原始 GSM8K 从 `answer` 最后一个 `####` 后提取参考值。没有 ID 时使用原文件行号，重新排序后应更新数据版本。
- 基础 API 的默认 `numeric_boxed@1` 解析最后一个完整的 `\boxed{...}`。历史标记格式可用 `NumericTask.hash_numeric()`，或同时把配置的 `contract` 改为 `numeric_hash@1` 并在模板中注明 `####`。补答只接受纯数值，不能带解释或单位。
- 手动创建 `ReasoningWorkflow` 默认按普通文本处理。带思考区段的模型须显式传入 `output_protocol=OutputProtocol()` 或 `OutputProtocol.from_config(model_config)`。`examples/10_numeric_workflow.py` 可用 `--model-config configs/models/deepseek-r1-distill-qwen-1.5b.json` 指定可见性，权重路径仍由 `--model` 指定。实验脚本自动读取[模型配置](model-compatibility.md)。
- 只在模型可见的回答区域识别自然答案。标记模式下，若模板打开 `<think>` 而模型尚未关闭，Workflow 为补答后缀添加关闭标记。其他协议可传 `OutputProtocol(start=..., end=...)`，普通纯文本场景也可用 `output_protocol=None` 关闭过滤。

## 4. 设置预算与策略

注册前已知的固定配额直接使用 `FixedPolicy`。需要在注册后读取初始状态再一次确定配额时，可传 `reasoning_policy=DeferredFixed(allocate)`。回调使用内部 Query ID 返回完整配额，成功提交后才绑定到 `StageResult.allocation`。逐轮调度的该字段为 `None`，请检查 `first_grant`、`granted`、`recycled` 与实际消耗。观测成本可在 `result.reasoning.diagnostics` 核对。详见[使用条件和示例](backend.md#5-在同一请求上读取隐藏状态)。

Python 的预算参数作用于**当前批次**。命令行示例的 JSON 配置则按每题额度乘本批实际条数得到批次预算，尾批也按此计算。

| 目标 | Python 调用参数 | JSON 配置字段 |
|---|---|---|
| 将补答包含在总额中 | `total_budget=128 * len(batch.inputs)` | `total_budget_per_query` |
| 保留固定推理额度，另加补答预留 | `reasoning_budget=128 * len(batch.inputs)` | `reasoning_budget_per_query` |

这两种入口必须二选一。以两题、每题预留 16 为例，固定总额 256 留给推理 224。固定推理 256 则共需 288。整个数据集只有一个总额时，请在应用中先拆分各批总额。

| `answer_budget` 参数 | 行为 |
|---|---|
| `AnswerBudget.none()` | 库的默认值。关闭补答，缺少答案时记为 `disabled` |
| `AnswerBudget.guaranteed(16)` | 默认示例。按准入题数预留每题 16，只有无有效答案的候选实际消耗 |
| `AnswerBudget.best_effort(pool_budget=12, max_tokens=8)` | 每批共享 12，按候选 ID 排序均分，每题最多 8。零额度候选记为 `no_credit` |

共享额度不能大于本批题数乘单题补答上限，尾批也必须满足。批大小可变时在应用侧按实际条数设定共享额度。两池余额分别留存。保证型只保证补答额度，模型仍可能答错。

默认推理策略按注册顺序均分。需要逐题指定时传入 `reasoning_policy=FixedPolicy({"a": 20, "b": 0})`，键必须精确覆盖本批样本 ID。单题推理额度不能超过 `reasoning_hard_cap`。显式零额度跳过推理，仍可使用预留补答额度。更换推理策略见 [Policy 开发](policy.md)。

## 5. 换成本地模型与真实后端

先按[后端指南](backend.md)准备模型和依赖。示例将模型窗口上限设为 2048，两种真实后端的默认驻留上限均为 32。下面的命令使用本机数据路径，按需替换。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export VBL_MODEL=models/llm/Qwen2.5-1.5B-Instruct
DATA=data/gsm8k/processed/v1/calibration.jsonl
PYTHONPATH=src .venv/bin/python examples/10_numeric_workflow.py \
  --backend transformers --data "$DATA" --limit 5 --batch-size 2 \
  --finalization-mode prompt_only --output results/hf-five
PYTHONPATH=.deps/vllm:src .venv/bin/python examples/10_numeric_workflow.py \
  --backend vllm --data "$DATA" --limit 5 --batch-size 2 \
  --task configs/tasks/numeric.json --workflow configs/workflows/fixed-total.json \
  --events --output results/vllm-five
```

切换到 DeepSeek 时，设置 `VBL_MODEL=models/llm/DeepSeek-R1-Distill-Qwen-1.5B` 并使用新的输出目录。Python 入口传入同一个后端的 `backend.model_adapter` 和 `VBLRuntime(backend)`。

- `prompt_only` 依靠指令引导，生成后仍校验数值格式。Transformers 使用此方式。
- `constrained` 要求补答解码支持指定约束。补丁版 vLLM 已验证数值正则。能力不匹配时在推理前报 `CapabilityError`，不会自动切换模式。正则无法保证分母非零或数值正确。
- 收到 `CapacityError` 时，检查批大小、可用 KV、原始 Prompt 长度和硬上限。保证型还会预检最长后缀和单题补答上限。共享型在实际拼接后超出上下文会记录 `context_limit`。程序不会截断题目来适配窗口。

## 6. 查看和重评结果

| 文件 | 用途 |
|---|---|
| `run_config.json` | 运行 ID、协议、模型和采样参数。示例额外记录原始数据指纹、配置与切片范围 |
| `predictions.jsonl` | 无标签的逐题预测。包含两阶段输入输出 IDs、文本、结束原因、答案来源和解析结果 |
| `workflow_summary.json` | 按批记录顺序、预留、实耗、剩余、补答输入长度及全局合计 |
| `events/<池 ID>/events.jsonl` | 启用 `--events` 后的调度和结算轨迹 |
| `evaluation/scores.jsonl` | 逐题参考值、正确性和不可评分原因 |
| `evaluation/evaluation_summary.json` | 评分参数、原始计数、分子分母与汇总指标 |

预测中 `natural` 表示直接采用推理答案，`forced` 表示采纳补答，`unanswered` 表示最终没有有效答案。判断是否尝试过补答应检查 `finalization`，一次失败的补答也计入实耗。输出包含原始题目和生成内容，分享前请核查。自定义运行元数据和策略诊断中不要放参考答案。

```bash
PYTHONPATH=src python3 -S examples/12_rescore.py results/vllm-five \
  --strict --output results/vllm-five-strict
```

重评命令读取示例 10 保存的数据配置，使用原文件内容校验 SHA-256。数据移位时可用 `--data` 指向相同文件。修改容差时使用 `--evaluation` 指定新配置。库调用可通过 `RunWriter` 逐批追加 `WorkflowResult`，之后使用 `Evaluator.evaluate_run(path, references)` 显式传入参考记录。

默认相对容差为 `1e-4`，绝对容差为 `1e-8`。严格模式比较规范化分数，`50%` 与 `1/2` 仍相等。有标签但未作答计错，缺失或损坏的参考值单独统计。分母为零时返回 `null`。重复样本键、预测文件损坏、版本冲突和未完整结算的运行会拒绝评分。指标定义见[架构第 6 节](../architecture/task-workflow.md)。

## 方案 E 与 MATH-500 数学符号任务

- **GSM8K 方案 E**：实验选择任务组件 `numeric_final` 时，使用 `Final Answer` 标记和 `numeric_final@1`。解析只读取可见回答，接受明确末尾标记、等价方框、Hash、成对强调及有限单位，冲突或后续还有推理则拒绝。截断的裸数字需换行结束，闭合方框可独立完成。无效时沿用纯数值补答。归档重评使用已记录的规范答案，改变解析协议须重新解析原始输出并重新判定是否补答。原 `numeric` 组件保留 Boxed 语义。
- **MATH-500 数学符号任务**：实验选择 `tasks/math_boxed.json`（`math_boxed@1`）与 `evaluation/math.json`（`math_equivalence`）时，由纯标准库 `MathTask` / `MathAnswerContract` 提取与规范化最后一个完整 `\boxed{...}` 表达式，补答采用 64-token `prompt_only`（[math_reasoning.json](../../configs/workflows/math_reasoning.json)），离线与在线评分均经 `build_scorer` 统一调用 `MathScorer`（规范化精确匹配 + `math_verify` / `sympy` 符号校验）。完整流程见 [MATH-500 实验手册](math500.md)。
