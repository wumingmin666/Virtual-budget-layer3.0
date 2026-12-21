# VBL Runtime

[新模型接入与双模型验证](docs/guides/add-model.md) · [配置架构与迁移](docs/architecture/model-onboarding.md)

VBL Runtime 是一个进程内的 LLM 输出 Token 预算控制框架。它让一批请求共享预算，支持逐步授权、暂停、续额和提前结束后的额度回收。研究者可以替换分配算法，同时保持推理、补答和评分条件一致。

[MIT](LICENSE) · Python 3.10+ · [在线开发者指南](https://wumingmin666.github.io/Virtual-budget-layer3.0/) · [开发第一个策略](docs/guides/first-policy.md) · [八种内置方法](docs/policies/README.md) · [完整文档](docs/README.md)

## 五分钟体验

下载源码或克隆后，从项目根目录执行。核心和 Fake 后端仅依赖 Python 标准库。

```bash
PYTHONPATH=src python3 examples/13_round_robin.py
```

两条请求共享 256 个推理 Token。第一条生成 50 个 Token 后结束。Fixed 让第二条使用 128 个，剩余 78 个闲置。RoundRobin 让第二条继续到 206 个。两种方法都遵守同一个预算上限。

## 安装与选择环境

| 目标 | 从全新工作目录开始 |
|---|---|
| 在自己的 Python 环境导入 VBL | 激活虚拟环境后执行 `python -m pip install -e .` |
| 开发、运行 CPU 测试 | `uv sync --locked --extra dev`，然后执行 `uv run --no-sync python -m pytest -q` |
| Transformers 生成 | `uv sync --locked --extra dev --extra hf`，参考[后端指南](docs/guides/backend.md) |
| 单模型 Hidden State 和学习型方法 | 在单独的全新工作目录按[补丁版 vLLM 安装指南](docs/guides/backend.md#2-新建环境)配置 Python 3.12 和 GPU 环境 |

项目不分发基础模型、正式数据、预测器权重或实验成绩。按[GSM8K 数据指南](docs/guides/gsm8k.md)或 [MATH-500 实验指南](docs/guides/math500.md)重建数据，或直接预览[GSM8K 主实验矩阵](experiments/gsm8k/qwen2.5-1.5b-instruct/main.json)与 [MATH-500 主实验矩阵](experiments/math500/qwen3-8b-nothink/main.json)。

```bash
PYTHONPATH=src python3 scripts/run.py \
  --config experiments/gsm8k/qwen2.5-1.5b-instruct/main.json --budgets 128 192 --formal --preview
```

预览无需 GPU。上例列出 48 个实验单元及缺少的预测器。追加 `--methods fixed round_robin greedy_finish` 可只展开三种方法。每个模型的运行参数统一来自 `main.json`，训练入口位于 `train/<method>.json`。默认运行使用独立开发集。正式运行必须显式指定 `--formal`。详见[实验指南](docs/guides/experiments.md)。

## 交互式教程

打开[在线开发者指南](https://wumingmin666.github.io/Virtual-budget-layer3.0/)，跟踪一道题的预算、模型状态与最终评分。离线使用时，可用浏览器打开本地 `docs/developer-site/dist/index.html`，也可以[导出单文件 HTML 和离线站点](docs/developer-site/README.md)。

## 当前能力

八个方法均已注册，详见[方法目录](docs/policies/README.md)。Fixed 和 RoundRobin 无需训练。GreedyFinish、KnapsackFinish、GreedyGain 从生成后端读取初始隐藏状态，LiveFinish、[LiveCorrect](docs/policies/live_correct.md) 和 [LiveGain](docs/policies/live_gain.md) 还会按轮次读取已变化的状态。


## 手动控制与批量生成

[目录导航](docs/README.md) · [模型兼容性与验收](docs/guides/model-compatibility.md) · [目录与职责](docs/architecture/overview.md) · [实验与资源配置](docs/guides/experiments.md)

从源码根目录执行。已经有本项目的 GPU 环境时，直接用 `.venv/bin/python`，避免用基础环境同步命令移除 GPU 包。

```bash
PYTHONPATH=src python3 examples/01_manual_control.py
PYTHONPATH=src python3 examples/02_fixed_batch.py
PYTHONPATH=src python3 examples/13_round_robin.py
```

第一条命令演示第 2 个 Token 后等待，续额后累计 5 个 Token，只进行一次 Prefill。第二条命令在同一个引擎上分别按均分和显式配额完成两批生成。第三条命令比较 Fixed 与 RoundRobin 在第一题提前结束时如何使用剩余额度。

```python
from vbl import VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl_policies import run_fixed

with VBLRuntime(FakeBackend()) as runtime:
    batch = run_fixed(
        runtime,
        {"a": FakeRequest(length=3), "b": FakeRequest(length=10)},
        total_budget=8,
        hard_cap=16,
    )

print(dict(batch.allocations))          # {'a': 4, 'b': 4}
print(batch.queries["a"].token_ids)     # (100, 101, 102)
print(batch.snapshot.consumed)          # 7
print(batch.snapshot.unallocated)       # 1
```

## 运行数值任务

以下示例只需要标准库。第一条命令演示两道题的推理、补答及评分，第二条展示逐阶段控制，第三条从原预测离线重评。请为每次运行选择新的输出目录。

```bash
PYTHONPATH=src python3 examples/10_numeric_workflow.py --output results/demo-math --events
PYTHONPATH=src python3 examples/11_staged_workflow.py
PYTHONPATH=src python3 examples/12_rescore.py results/demo-math --strict --output results/demo-strict
```

## 使用自己的数据集和模型

克隆仓库后，`data/` 和 `models/` 预留给用户放置数据集和模型权重。上面的示例使用内置样例和 Fake 后端，可以直接执行。

- 数据集放入 `data/`，在 `configs/datasets/` 登记分区、格式和字段映射。
- 模型放入 `models/`，在 `configs/models/` 指定模型目录。模型目录应包含权重、配置和分词器文件。

使用已有实验配置时，按[实验指南](docs/guides/experiments.md)中的示例目录放置文件即可。仓库和发行包不包含正式数据集或模型权重。

## 如何选择入口

| 希望完成的工作 | 阅读资料 |
|---|---|
| 理解整体设计、模块职责和任务扩展边界 | [架构设计说明](docs/architecture/overview.md) |
| 运行 GSM8K / MATH-500、配置强制作答或离线重评 | [Task 与 Workflow 使用指南](docs/guides/task-workflow.md) · [MATH-500 实验手册](docs/guides/math500.md) |
| 理解任务、预算和评分边界 | [Task 与 Workflow 架构](docs/architecture/task-workflow.md) |
| 理解预算守恒、并发和原请求续跑 | [核心机制](docs/architecture/runtime.md) |
| 手动控制、Fixed、事件、资源释放 | [使用指南](docs/guides/runtime.md) |
| 查参数、结果与异常 | [API 参考](docs/api/reference.md) |
| 了解八种预算分配方法及架构 | [方法目录](docs/policies/README.md) · [动态策略架构](docs/architecture/policies.md) |
| 采集一次并训练六种方法 | [共享轨迹指南](docs/guides/shared-trajectories.md) · [只读检查示例](examples/14_shared_trajectories.py) |
| 训练独立预测器、切换策略并汇总结果 | [实验指南](docs/guides/experiments.md) |
| 使用固定分配或开发自己的调度策略 | [Fixed 方法说明](docs/policies/fixed.md) · [Policy 开发](docs/guides/policy.md) |
| 安装 GPU 依赖、准备 vLLM、开发后端 | [Backend 指南](docs/guides/backend.md) |
| 更换数据集与模型 | [扩展指南](docs/guides/extension.md) |

## 开发环境

```bash
uv sync --locked --extra dev
uv run --no-sync python -m pytest -q
uv run --no-sync ruff check src tests examples adapters scripts tools
uv run --no-sync ruff format --check src tests examples adapters scripts tools
uv run --no-sync mypy src
```

`vbl` 管理执行、观测、模型适配及通用策略协议。`vbl_policies` 提供八种策略和批处理入口。二者随同一个发行包安装，可以单独导入 `vbl`。示例和验收脚本在发行源码中。真实模型通过本地路径指定。

同一发行包还提供 `vbl_datasets`、`vbl_tasks`、`vbl_workflows`、`vbl_evaluation` 和 `vbl_experiments`。实验脚本和预设配置从源码根目录使用。内置任务包括数值问答（`NumericTask`）与通用数学符号解答（`MathTask` / `math_boxed@1`），内置八种预算分配方法。训练、其他任务及策略可沿各自的接口扩展。

## 许可

项目自有代码采用 [MIT 许可](LICENSE)。vLLM 补丁及离线文档字体的来源和许可见[第三方声明](THIRD_PARTY_NOTICES.md)。

## 贡献与引用

提交修改前请阅读[贡献指南](CONTRIBUTING.md)。如果在研究中使用 VBL Runtime，请注明实际使用的版本，引用信息见 [CITATION.cff](CITATION.cff)。未发布的修改建议同时记录提交号。

站点维护、离线导出、版本校验和发布草稿流程见[发布指南](docs/guides/publishing.md)。
