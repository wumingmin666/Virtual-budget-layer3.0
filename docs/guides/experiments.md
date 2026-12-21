# 实验与资源使用指南

[目录](../README.md) · [架构与资源目录](../architecture/overview.md) · [策略方法](../policies/README.md) · [算法开发与公平对比规范](algorithm-development.md)

模型配置与三种上限见[模型接入教程](add-model.md)。本指南适用于 v03 源码目录。示例从项目根运行。四个正式入口分别负责采集、训练、运行和重新评分。分析工具按需执行。安装说明见[后端指南](backend.md)。已有 GPU 环境请直接使用项目虚拟环境。

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
```

## 选择运行方法

每个模型只维护一份 `main.json`。省略 `--methods` 将运行其中所有方法。传入一个或多个方法 ID 时，按配置中的顺序筛选，完整保留各自的 options 和 predictor_version。重复或未登记的 ID 会报错。仅检查所选方法的权重。运行清单记录实际子集，恢复时使用相同的选择。

| 目标 | 参数或文件 |
|---|---|
| 仅运行 Fixed | `--config "$x/main.json" --methods fixed` |
| 对照某种算法 | `--config "$x/main.json" --methods fixed round_robin greedy_finish` |
| 免 GPU 演示 | `--config "$x/fake.json"` |
| 训练单个预测器 | `scripts/train.py --config "$x/train/greedy_finish.json"` |

## 开发与正式实验

运行时使用 --config 选择配置，以下示例的两档预算只用于说明命令，可按任务更换。默认运行 development。GSM8K 使用 calibration.jsonl 前 64 题，剩余 709 题用于校准。两个视图共享文件摘要，按固定偏移切分。训练、验证和测试各自使用独立文件。开发时使用项目外临时输出。正式测试必须显式传入 `--formal`，禁止同时使用 `--limit` 或 Fake。正式 Fixed 仅允许均分。自定义方法参数放入各自的 options，完整保留在清单中。

```bash
"$py" scripts/run.py --budgets 128 192 --config "$x/main.json" --preview
"$py" scripts/run.py --budgets 128 192 --config "$x/main.json" --formal --preview
```

预览仅读取配置并列出预测器发布文件是否存在。八种方法、两档预算和三个种子共 48 个单元。正式评测前，六种学习方法使用[公共采集入口](shared-trajectories.md)，对一份原始库只需采集一次。每个方法单独训练，默认权重版本为 final-1。保留整个预测器版本目录，包括 publication.json、训练配置、选模报告和权重。发布清单用于发现文件变化，不能替代可信来源。使用 `--formal --check` 检查实际资源，去掉 `--check` 才启动正式生成。恢复时必须匹配分区、题序、版本、权重、依赖和源代码。开发结果不得用于主排名。

## 1. 放置数据集和模型

先按[数据准备指南](gsm8k.md)从上游文件生成 GSM8K。克隆后，`data/` 和 `models/` 中没有实验数据和模型权重。按所选配置创建子目录并放入文件即可。以下是 GSM8K 和 Qwen2.5-1.5B-Instruct 的默认布局。

```text
data/gsm8k/processed/v1/
├── test.jsonl           # 测试、重评分
├── train.jsonl          # 采集、训练
├── validation.jsonl     # 采集、训练
└── calibration.jsonl    # 前 64 题开发，其余 709 题校准

models/llm/Qwen2.5-1.5B-Instruct/
├── config.json
├── tokenizer_config.json
├── tokenizer.json
├── model.safetensors
└── …                    # 保留模型自带的其他配置与词表文件
```

| 想运行的内容 | 需要准备的文件 |
|---|---|
| `examples/02_fixed_batch.py`、`examples/10_numeric_workflow.py` | 无需下载资源，使用 Fake 和内置样例 |
| 第 2 节的 GSM8K Fake 实验 | 已处理的 `calibration.jsonl` |
| Fixed 正式测试 | 测试集和完整生成模型目录 |
| GreedyFinish 正式测试 | 测试集、匹配的生成模型，以及该方法的 `predictor.json` 和其中指定的权重 |
| 公共采集和六种学习方法的训练 | 训练集、验证集和匹配的生成模型 |

若使用分片权重，请保留索引与所有分片。需要自行训练时见第 4 节。

预设 GSM8K 配置会核对所需分区的样本数和 SHA256。原始 GSM8K、不同划分或自己处理的文件可能与预设清单不同。请用新的数据集配置和清单记录实际文件，并在实验配置中选择对应的 `dataset`。更换模型时，`model` 填写 `configs/models/` 下配置文件的名称，不含 `.json`。

根目录优先级从高到低为 CLI、环境变量、本机 `configs/paths.local.json`、项目默认值。可参照 [paths.example.json](../../configs/paths.example.json)。例如 `--model-root $HOME/vbl-models` 对应 `VBL_MODEL_ROOT`，该根下仍需有 `llm/Qwen2.5-1.5B-Instruct`。路径调整不会改变内容指纹。正式运行显式的 `--config` 和 `--output` 按命令所在目录解析，配置内 `base` 相对于该配置文件，组件相对于资源根。

新增分区时在 `configs/datasets/` 登记清单和映射。可参考 [GSM8K 版本清单](../../configs/datasets/gsm8k/v1.manifest.json)。格式支持 `gsm8k` 与 `jsonl`，自定义列通过 `fields` 传给适配器。测试集无需配套训练集。注册模型时在 `configs/models/` 声明路径和精度。不同基础模型应使用独立、匹配的预测权重。

## 2. 先验证工作流

以下临时验证使用同一个项目外目录。先在本次终端执行一次，再运行后面的示例。试训权重、缓存、轨迹、临时配置和分析输出都放在该目录。核对并汇报结论后，删除本次创建的临时目录。正式训练和正式实验使用独立的持久目录。

```bash
trial=$(mktemp -d /tmp/vbl-trial.XXXXXXXX) || exit 1
```

```bash
out="$trial/first-fake"
"$py" scripts/run.py --config "$x/fake.json" --limit 39 --output "$out"
"$py" scripts/evaluate.py --config "$x/fake.json" \
  --cell "$out/runs/fixed/budget-128/seed-0" --output "$out/review-fixed"
"$py" -m tools.analysis.summarize "$out" --output "$out/report"
```

该例使用开发分区前 39 题及预设的 Fake 输出，做流程检查，不能报告为模型成绩。完全没有本地数据时可运行 `PYTHONPATH=src python3 examples/02_fixed_batch.py`。演示数据在 `examples/data/`，示例 10 使用 `configs/datasets/gsm8k-demo.json`。

## 3. 使用已训练 Predictor 做对照

```bash
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
cfg="$x/main.json"
"$py" scripts/run.py --budgets 128 192 --config "$cfg" --methods fixed round_robin greedy_finish --check
"$py" scripts/run.py --budgets 128 192 --config "$cfg" --methods fixed round_robin greedy_finish --limit 39 --record-level decision \
  --output "$trial/gf39"
```

`--check` 解析模型、权重、数据和方法协议，不启动生成引擎。真实生成需要可用 GPU 和补丁版 vLLM。`--limit` 取前 N 题和首个种子。省略该参数默认使用完整开发分区，本节示例为 3 种方法 × 2 档预算 × 3 个种子。要仅运行 Fixed，将方法选择改为 `--methods fixed`。`scripts/run.py` 必须显式指定配置。

- `--record-level basic` 为默认设置，保存逐题预测、评分、耗时、预算和完成摘要。`decision` 增加决策、候选消耗及已执行授权。`trace` 记录完整事件。评分与预算校验始终执行。
- `--output` 指向新的运行目录。省略时正式结果进入 `results/experiments`，开发结果默认进入系统临时目录，可用 `--result-root` 指定其他目录。恢复时使用原命令并增加 `--resume` 和显式原输出目录。设置、权重、源码或依赖不匹配会拒绝。中断单元移入 `incomplete/` 后重跑，已完成单元校验摘要后跳过，发现损坏时保留现场。
- `scripts/evaluate.py` 的 `--cell` 选择一个方法、预算和种子。重评分要求原始分区摘要匹配，`--scorer` 可另选评分 JSON。保存到新目录，原有评分保持不变。此步骤不加载生成模型。
- 运行时不加载训练包或 `tools/`。通过 Python 直接装配初始预测方法、LiveCorrect 或 LiveGain 时，传入 `model_sha256=fingerprint(model_files(model_dir))`，调用方须保证使用该模型和匹配的模板、采样及任务协议。

配置继承为单层顶级字段覆盖。`base.json` 指定任务、工作流、数据集、模型、后端 profile、采样和运行上限。`methods` 按 ID 引用 `configs/policies/`。例如 `{"policy":"greedy_finish","predictor_version":"final-1","options":{"capacity":8}}` 只覆盖策略槽位，后端驻留上限保持原值。更换预算不需要重复训练同一份 Predictor。当前统一矩阵通过配置驱动支持数值任务（`numeric_*` + `NumericScorer`）和通用数学符号任务（`math_boxed@1` + `MathScorer`，见 [MATH-500 手册](math500.md)），支持保证补答、Fake 验收和 BF16 vLLM 正式运行。Transformers 仍可通过基础 API 和示例 06 使用。

`--check` 校验实验配置、资源与协议，不启动 GPU Worker。GreedyFinish、KnapsackFinish、GreedyGain、LiveFinish、LiveCorrect 和 LiveGain 需要[补丁版 vLLM V1](backend.md#5-在同一请求上读取隐藏状态)，前三种只取初始状态，三种 Live 方法还读取已变化的边界。

六种学习型方法的 `feature_source` 记录实验预检得到的提供者、`boundaries`、`width`、`dtype` 和 `sample_recovery`。`boundary` 表示最晚需要观测的位置。三个 Live 方法均需要初始和前缀观测。实际 Worker 能力在请求注册后再次核验，详见[模型兼容性与验收](model-compatibility.md)。

三个初始预测方法的 `manifest.json → methods → 方法标识 → feature_source` 和单元 `run_config.json → metadata → method → feature_source` 记录 `provider=vllm_v1`、`boundary=prompt_end`、`feature=post_norm_last_valid_bf16_v1`。训练清单描述离线来源。缺少该字段的历史运行要按当时的源码与报告识别，不进入主表。对照计时应分开看 `observation_seconds`、`prediction_seconds` 和 `solve_seconds`，三项已包含在推理阶段墙钟内。

LiveCorrect 的 `feature_source.boundary` 为 `committed_prefix`。其正式版本名为 `final-1`，从共享轨迹提取自然输出与条件标签，使用独立的 `head.safetensors`。见[小规模复现与回放](../policies/live_correct.md#73-运行与接入)。

[LiveGain](../policies/live_gain.md#73-运行与接入) 同样使用 `final-1`，从共享轨迹独立准备前缀补答与评分。私有准备、训练和运行须使用匹配的补答协议。

## 4. 共享采集、独立训练与选模

六种学习方法的[完整操作与复用说明](shared-trajectories.md)包括增量采集、只准备数据与来源校验。首次小样本试验请选择未占用的版本。以下采集需要 GPU。

```bash
export PYTHONPATH=.deps/vllm:src
"$py" scripts/collect.py --config "$x/collect.json" \
  --artifact-root "$trial/artifacts" --version raw-trial --smoke 32 16 --engine vbl
"$py" scripts/train.py --config "$x/train/greedy_finish.json" --artifact-root "$trial/artifacts" \
  --source-version raw-trial --version trial1
```

`--smoke 32 16` 表示取前 32 道训练题和 16 道验证题。试验版本仅限开发分区。试训时将运行配置副本放到 `$trial`，把 `base` 改为公共配置的绝对路径、GreedyFinish 的 `predictor_version` 改为 `trial1`。运行时传入 `--methods fixed round_robin greedy_finish --budgets 128 192 --artifact-root "$trial/artifacts" --limit 39 --output "$trial/test"`。正式采集去掉 `--smoke`，采集和训练都去掉临时 `--artifact-root`，使用正式版本号和完整分区。

公共采集在两种引擎下均保留完整输出 Token IDs。两种 Gain 方法从原始轨迹生成补答时使用补丁版 vLLM。采用原生采集时单独启动进程，将采集命令改用 `PYTHONPATH=.deps/vllm-clean:src` 和 `--engine native`。`--sequences` 与 `--memory` 控制原生引擎并发与显存比例，默认 1152 和 0.45。推理对照仍使用补丁版。

中断时使用原采集参数重试，会检查同版本待发布目录中的分片。两条命令都支持 `--check`。公共原始库位于 `artifacts/trajectories/<dataset>/<model>/<trajectory_version>/`，默认来源为 final-v1。每个模型实验目录只有一份 `collect.json`。训练输入版本由 `trajectory_version` 选择，输出权重版本由 `version` 指定。所有权重均位于 `artifacts/predictors/<dataset>/<model>/<method>/<version>/`，请保留完整发布目录。三种 Live 方法各自按前缀缓存 BF16 特征，保存 `selection.json` 和入选的 `head.safetensors`。LiveGain 的 `bce_only/` 权重仅供离线回放。

## 5. 可选研究工具

```bash
export PYTHONPATH=src
"$py" -m tools.policies.greedy_finish.scheduling "$trial/gf39" \
  --output "$trial/gf39/scheduling.json"
key=gsm8k/qwen2.5-1.5b-instruct/greedy_finish/trial1
"$py" -m tools.policies.greedy_finish.replay --rates 128 192 \
  --predictor "$trial/artifacts/predictors/$key" --output "$trial/replay-trial1.json"
```

调度分析要求 Decision 或 Trace。回放需要完整的预测器发布目录、相应模型、数据集与匹配的公共原始版本。首次回放单独准备留出题的特征及所需标签，后续回放按需复用。离线缓存和原始库都不参与正式推理。

## 6. 数据审计和跨运行比较

```bash
"$py" -m vbl_experiments.partitions --config "$x/main.json"
```

这是显式的离线清单核验，会读取所有分区并检查文件摘要、切片范围、重复 ID 和统一空白及大小写后的重复题面。不会生成答案。开发运行只加载 development 对应文件。登记新数据集时准备 train、validation、development 和 test 分区，审阅核验命令给出的 training_identity 后写入数据清单。分区可用 source_samples 标明原文件记录数，offset 指定起始行偏移，samples 指定视图大小。

使用 `python -m tools.analysis.summarize RUN_A --compare-with RUN_B --output NEW_DIR` 核验两个完整运行的公共配置、样本顺序、模型、依赖和代码摘要，允许方法及其选项不同。只输出 RUN_A 报告，不合并两个目录。单独汇总未完成矩阵时列出缺失项，跳过整组排名。逐单元 CSV 提供直接正确、补答、零推理与推理余额，公共采集成本见来源清单的 `statistics`，各方法的准备与拟合成本见 `predictor.json` 的 `metadata`。速度比较另行统一预热并轮换执行顺序。

### 显式选择实验

运行和数据分区审计均需传入 `--config`。运行时可用 `--budgets` 后接一个或多个正整数覆盖实验预算。采集、训练、分区审计和归档重评无需提供运行预算或运行种子。v3 配置可使用 `runtime.max_model_len` 和 `workflow_overrides.reasoning_hard_cap`，运行预览打印有效值及来源。v2 仍沿用后端优先顺序，不接受新增覆盖字段。

## 新环境验收

先在没有预测器的环境核对矩阵。以下示例显式传入两档预算，八方法和三个种子应有 48 个单元，六份预测器显示缺失。按实际预算个数调整预期。

从源码根目录启动，前两条不需要模型或数据。第三条为独立数据审计，要求所有输入分区可读，不执行生成。

```bash
export PYTHONPATH=src
x=experiments/gsm8k/qwen2.5-1.5b-instruct
python3 scripts/run.py --budgets 128 192 --config "$x/main.json" --formal --preview
.venv/bin/python -m pytest -q tests/experiments
.venv/bin/python -m vbl_experiments.partitions --config "$x/main.json"
```

按[实验指南](experiments.md)执行开发集 Fake 小批次、独立重评分和汇总。运行级标识隔离恢复点，公共条件摘要用于跨目录比较。命令行试训使用项目外临时产物根，复核汇报后清理。

### 正式运行前

按[公平对比规范](algorithm-development.md)冻结数据、公共设置、方法参数和新权重。检查模型、补丁、分区、输出位置和生成协议，明确记录已接触的测试样本和用途。项目开发期间曾使用部分 GSM8K 测试题进行功能验收，发布研究结果时需披露，不能声称测试集完全未见。更换设置后另建实验组。完整方法比较允许不同超参数，单因素结论需要对应消融。
