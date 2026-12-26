# Qwen3-8B-NoThink 与 DeepSeek-R1-Distill-Llama-8B 在 MMLU-Pro 上的八方法正式实验方案与执行手册

本文档冻结 `Qwen/Qwen3-8B`（Non-thinking 模式，`qwen3-8b-nothink`）与 `DeepSeek-R1-Distill-Llama-8B`（原生 Thinking 模式，`deepseek-r1-distill-llama-8b`）在 `MMLU-Pro`（全 14 学科）上对比全部 8 种 VBL 预算分配策略的正式实验口径。**两个模型严格共享同一套数据集划分、Prompt 模板、三档预算（`[256, 512, 768]`）、上限、调度时间片、采集抽样数与随机种子**（与 `gsm8k` 双模型方案保持同等对称口径；比较时仅保留各自模型原生 chat template 的思考模式差异）。测试集 `test.jsonl` 仅用于最终 `--formal` 评测，严禁参与任何调参或选模。

---

## 1. 研究目标与八方法范围

在完全相同的题序、数据划分、任务 Prompt、生成协议、受限补答规则、评分口径和批次推理预算下，比较以下 8 种预算分配策略的最终正确率、无补答正确率、自然完成率、补答触发率、实际 Token 消耗与端到端运行成本：

| 类别 | 方法 ID | 观测需求 | 调度参数（两模型一致） |
|---|---|---|---|
| 免训练基线 | `fixed` | 无 | 批次内均分预算 |
| 免训练基线 | `round_robin` | 无 | `quantum = 64`, `capacity = 8` |
| 初始状态预测 | `greedy_finish` | `prompt_end`（4096 维 BF16） | `quantum = 64`, `capacity = 8` |
| 初始状态预测 | `knapsack_finish`、`greedy_gain` | `prompt_end`（4096 维 BF16） | 一次性分配 |
| 在线前缀预测 | `live_finish`、`live_correct` | `prompt_end` + `committed_prefix` | `quantum = 64`, `capacity = 8` |
| 在线前缀预测 | `live_gain` | `prompt_end` + `committed_prefix` | `quantum = 128`, `capacity = 8` |

---

## 2. 冻结的公共实验条件与 Prompt 模板（双模型与八方法严格共享）

### 2.1 公共数据、后端与评分口径

| 维度 | 冻结配置 | 对应文件 / 依据 |
|---|---|---|
| **上游数据集** | `TIGER-Lab/MMLU-Pro`（原始 `test.jsonl` 12,032 题，覆盖全部 **14 个学科**；每题实际选项数 3–10，其中 10 选项占 83.0%） | `data/mmlu_pro/raw/test.jsonl`、`data/mmlu_pro/raw/upstream.json` |
| **数据版本与确定性划分** | `mmlu_pro` `v1`（由 [prepare_mmlu_pro.py](../../scripts/prepare_mmlu_pro.py) 按 14 学科比例分层无重叠切分，固定 `seed = 42`，0 丢弃、0 重复，SHA-256 冻结校验） | [mmlu_pro.json](../../configs/datasets/mmlu_pro.json)、[v1.manifest.json](../../configs/datasets/mmlu_pro/v1.manifest.json) |
| **五分区规模** | `train`: **2,000**、`validation`: **350**（按 `protocol.py` 自动切为 200 选模 + 150 独立回放）、`test`: **500**、`development`: **64**、`calibration`: **9,118** | 全部 14 学科在 `train` / `validation` / `test` 中严格按原比例分层 |
| **批次划分** | `batch_size = 16` | 测试集 500 题共 32 批（前 31 批各 16 题，末批 4 题），尾批预算按实际题数计算 |
| **推理后端（24 GB 适配）** | 补丁版 vLLM 0.31.0 V1 单卡同步 eager，`gpu_memory_utilization = 0.90`，`resident_capacity = 16` | [vllm-8b-24g.json](../../configs/backends/vllm-8b-24g.json)（独立于原有 48 GB 配置 `vllm-8b.json`） |
| **推理采样** | `temperature = 0.7`，`top_p = 0.95`，`ignore_eos = false`；正式评测随机种子 `[0, 1, 2]` | [reasoning.json](../../configs/sampling/reasoning.json) |
| **任务与补答协议** | 契约 `choice_abcdefghij@1`（支持 A–J，动态渲染实际 3–10 选项，兼容 `### Final Answer: X` 等 Markdown 标题及空标题段落）；补答 `guaranteed`、`max_tokens = 4`、`finalization_mode = constrained`（结构化枚举 A–J）、贪心解码、`finalize_on_policy_finish = true` | [choice_abcdefghij.json](../../configs/tasks/choice_abcdefghij.json)、[choice_reasoning.json](../../configs/workflows/choice_reasoning.json)、[choice.py](../../src/vbl_tasks/contracts/choice.py) |
| **评分协议** | `ChoiceScorer(method="choice_exact", choices=["A".."J"])`，全部 500 题入分母，在线评分与 `scripts/evaluate.py` 离线重评逐字节一致 | [choice_abcdefghij.json](../../configs/evaluation/choice_abcdefghij.json) |

### 2.2 共享任务 Prompt 模板（[choice_abcdefghij.json](../../configs/tasks/choice_abcdefghij.json)）

两个模型共用完全一致的推理与补答模板（`policy = "native_default"`，无自定义 system prompt）：

- **推理阶段 `template`**：
  ```text
  Answer the following multiple-choice question step by step. End your response with "Final Answer: X" where X is the single option letter (A, B, C, D, E, F, G, H, I, or J).

  Question:
  {question}
  ```
- **强制补答 `instruction`**：
  ```text

  Return only the single option letter (A, B, C, D, E, F, G, H, I, or J) with no explanation.
  Final Answer: 
  ```
  当 `<think>` 块未闭合即触发截断时，[ModelIO.suffix](../../src/vbl_workflows/model_io.py) 自动在前面拼接 `\n</think>` 再接补答指令。
- **模型层模板差异**：`qwen3-8b-nothink` 启用 `chat_template_kwargs: {"enable_thinking": false}`；`deepseek-r1-distill-llama-8b` 沿用模型原生 `<think>` 模板。

---

## 3. 摸底实测结果摘要（140 题分层，14 学科 × 10 题）

| 指标 | `qwen3-8b-nothink` (`cap = 1536`) | `deepseek-r1-distill-llama-8b` (`cap = 4096`) |
|---|---:|---:|
| **0-token 直接补答准确率** | **45.00%** (63/140) | **22.14%** (31/140) |
| **B=256（含补答准确率 / 自然完成率）** | `48.57%` / `3.6%` | `29.29%` / `0.0%` |
| **B=512（含补答准确率 / 自然完成率）** | `57.14%` / `43.6%` | `35.00%` / `0.0%` |
| **B=768（含补答准确率 / 自然完成率）** | `60.00%` / `74.3%` | `35.00%` / `1.4%` |
| **B=1536（含补答准确率 / 自然完成率）** | `63.57%` / `94.3%` | `46.43%` / `26.4%` |
| **无约束输出长度（均值 / P50）** | `659` / `564` | `2788` / `2982` |
| **全划分最大 Prompt 长度**（`train / val / test`） | `1544` / `1133` / `1544` | `1274` / `1101` / `1179` |

---

## 4. 双模型统一冻结参数总表

两个模型除基础权重与 chat template 开关外，**所有上下文、上限、预算、抽样数、预测网格与训练超参均严格统一**，且均通过真实分词器 `check_context` 校验（`max_prompt + 2048 + answer_reserve ≤ 4096`）：

| 参数 | `qwen3-8b-nothink` | `deepseek-r1-distill-llama-8b` |
|---|---|---|
| **基础模型路径** | `models/llm/Qwen3-8B`（BF16） | `models/llm/DeepSeek-R1-Distill-Llama-8B`（BF16） |
| **模板开关 `chat_template_kwargs`** | `{"enable_thinking": false}` | 无（原生 Thinking） |
| **输出可见性协议 `output_protocol`** | `tagged`（`<think>` / `</think>`） | `tagged`（`<think>` / `</think>`） |
| **后端配置** | `vllm-8b-24g`（`gpu_memory_utilization = 0.90`, `resident_capacity = 16`） | **一致** |
| **上下文窗口 `runtime.max_model_len`** | **`4096`** | **`4096`** |
| **采集上限 `collection.hard_cap`** | **`2048`** | **`2048`** |
| **采集每题抽样 & 种子** | **`samples_per_question = 4`**（`2,350 × 4 = 9,400` 轨迹），**`seed = 1601`** | **一致** |
| **预测器训练上限 `data.hard_cap`** | **`2048`** | **`2048`** |
| **Finish / Correct 训练抽样 & 步长** | **`draws = 4`**，**`interval = 64`**（32 格） | **一致** |
| **Gain 训练抽样 & 步长** | **`draws = 2`**，**`interval = 128`**（16 格） | **一致** |
| **预测器网络与优化超参** | `hidden_dim = 128`, `dropout = 0.1`, `lr = 3e-4`, `wd = 0.01`, `seeds = [0,1,2]`；初始头 `bs=128 / epochs=50 / patience=5`，Live 头 `bs=1024 / epochs=20 / patience=3` | **一致** |
| **分片策略并发限制 `capacity`** | **`8`**（5 个分片/滚动策略） | **`8`** |
| **正式评测单题上限 `reasoning_hard_cap`** | **`1536`** | **`1536`** |
| **正式评测预算档 `--budgets`** | **`256 512 768`** | **`256 512 768`** |
| **正式评测单元数** | 8 方法 × 3 预算 × 3 种子 = **72 单元** | 8 方法 × 3 预算 × 3 种子 = **72 单元** |
| **实验配置目录** | [experiments/mmlu_pro/qwen3-8b-nothink](../../experiments/mmlu_pro/qwen3-8b-nothink/main.json) | [experiments/mmlu_pro/deepseek-r1-distill-llama-8b](../../experiments/mmlu_pro/deepseek-r1-distill-llama-8b/main.json) |
| **Predictor 配置** | `configs/predictors/*/qwen3-8b-nothink-mmlu_pro.json` | `configs/predictors/*/deepseek-r1-distill-llama-8b-mmlu_pro.json` |

---

## 5. 24 GB GPU 显存适配机制与资源预算

### 5.1 已落地的 4 项 24 GB 显存防 OOM 机制（对 48 GB 机器零负面影响）

1. **高利用率独立后端配置（[vllm-8b-24g.json](../../configs/backends/vllm-8b-24g.json)）**：`gpu_memory_utilization = 0.90`，扣除权重（Qwen3 `15.5 GiB` / DS-Llama `15.25 GiB`）与 eager 激活（`~1.3–1.5 GiB`），仍保留 **~4.3–4.7 GiB KV Cache**（Qwen3 约 3.0 万 tokens、DS-Llama 约 3.85 万 tokens）。
2. **分片策略并发上限 `capacity = 8`**：5 个分片/滚动策略将同时驻留数压至 `8`，Stage 3 在线 KV Cache 峰值仅 `~1.2–2.2 GiB`。
3. **Stage 2 隐状态提取自动微批（[hidden.py](../../src/vbl_policies/common/hidden.py)）**：检测到单卡显存 `< 30 GiB` 自动限制单次前向 padded tokens `<= 4096`（支持 `VBL_HIDDEN_MAX_TOKENS` 覆盖），将特征提取峰值显存压稳至 `~16–17 GiB`；48 GB 机器保持原路径不变。
4. **vLLM 退出显存即时回收（[vllm.py](../../src/vbl/backends/vllm.py#L309-L319) & [hidden.py](../../src/vbl_policies/common/hidden.py)）**：在 `VBLBackend.shutdown()` 与 `load_backbone()` 入口执行 `gc.collect()` + `torch.cuda.empty_cache()`，防止 `greedy_gain` / `live_gain` 切换加载 HF backbone 时 OOM。

### 5.2 磁盘与单卡（24 GB GPU）耗时预估

| 指标 | `qwen3-8b-nothink` | `deepseek-r1-distill-llama-8b` |
|---|---|---|
| **Stage 1：共享轨迹采集**（`--engine native --memory 0.90 --sequences 32`，9,400 条） | ~1.0–1.5 小时 | ~2.5–3.5 小时 |
| **Stage 2：6 个 Predictor 训练**（Finish 4 draws / Gain 2 draws，补答仅 4 tok） | ~3.0–4.5 小时 | ~4.5–6.0 小时 |
| **Stage 3：正式 72 单元评测**（`test = 500`，`--budgets 256 512 768`） | ~14–18 小时 | ~16–22 小时 |
| **合计耗时（单卡 24 GB）** | **~18–24 小时（~0.8–1 天）** | **~23–31 小时（~1–1.3 天）** |
| **磁盘占用**（特征缓存 + 轨迹 + 评测结果） | ~2.5–3.5 GiB | ~3.5–4.5 GiB |

---

## 6. 换机部署与标准分阶段执行流程

在目标 24 GB 机器上拉取主分支，拷入权重目录 `models/llm/{Qwen3-8B,DeepSeek-R1-Distill-Llama-8B}` 与打包好的 `data/mmlu_pro/`（20 MB，包含已冻结的 `processed/v1`）后按如下流程执行：

### Step 0：校验 `mmlu_pro` v1 数据划分（只需执行一次）

```bash
# 若仅拷贝了 data/mmlu_pro/raw/test.jsonl，先运行重建脚本；若已拷贝整个 data/mmlu_pro/ 则跳过此行：
# PYTHONPATH=src .venv/bin/python scripts/prepare_mmlu_pro.py

PYTHONPATH=src .venv/bin/python -m vbl_experiments.partitions \
  --config experiments/mmlu_pro/qwen3-8b-nothink/main.json
```

### 公共环境变量与模型切换（两模型共用同一套预算与采集参数）

```bash
# 选择要跑的模型（二选一）：
MODEL=qwen3-8b-nothink
# MODEL=deepseek-r1-distill-llama-8b

X="experiments/mmlu_pro/$MODEL"
BUDGETS="256 512 768"
PY=".venv/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
```

### Step A：Stage 1 共享原始轨迹采集

```bash
PYTHONPATH=src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.90 --sequences 32 --check

PYTHONPATH=src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.90 --sequences 32
```

### Step B：Stage 2 训练 6 个预测器 + Gate 2C 预检

```bash
for method in greedy_finish knapsack_finish live_finish live_correct greedy_gain live_gain; do
  echo "=== Training $MODEL / $method ==="
  PYTHONPATH=.deps/vllm:src "$PY" scripts/train.py --config "$X/train/$method.json"
done

PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" --budgets $BUDGETS --formal --preview
PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" --budgets $BUDGETS --formal --check
```

### Step C：Stage 3 正式 8 方法评测（72 单元）

```bash
OUT="results/experiments/mmlu_pro/$MODEL/formal-v1"
PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" \
  --budgets $BUDGETS \
  --formal \
  --output "$OUT"
```

> 若中途意外中断，使用**完全相同的命令追加 `--resume`** 即可跳过已完成单元并续跑。

### Step D：Stage 4 官方汇总与独立离线重评验收

```bash
PYTHONPATH=src "$PY" -m tools.analysis.summarize "$OUT" --output "$OUT-summary"

for method in fixed round_robin greedy_finish knapsack_finish greedy_gain live_finish live_correct live_gain; do
  PYTHONPATH=src "$PY" scripts/evaluate.py \
    --config "$X/main.json" \
    --cell "$OUT/runs/$method/budget-256/seed-0" \
    --output "/tmp/vbl-rescore-mmlu_pro-$MODEL-$method"
done
```

---

## 7. 正式发布前核对清单

- [ ] 核对 `vbl_experiments.partitions` 通过，5 个分区无重叠且 `training_identity` 与 [v1.manifest.json](../../configs/datasets/mmlu_pro/v1.manifest.json) 一致。
- [ ] 核对 `$OUT/completed.json` 与全部 72 个单元各自的 `completed.json` 完整无缺，无未清理的 `incomplete/` 目录。
- [ ] 核对 `manifest.json` 中 6 个学习型方法共享同一 `source_sha256`，且两个模型共享同一套 `budgets = [256, 512, 768]`、`quantum`、`capacity`、`hard_cap` 与评分协议。
- [ ] 核对 8/8 离线重评的 `scores.jsonl` 与 `evaluation_summary.json` 与在线结果逐字节一致。
