# Qwen3-8B-NoThink 与 DeepSeek-R1-Distill-Llama-8B 在 MMLU-Pro 上的八方法正式实验方案与执行手册

本文档冻结 `Qwen/Qwen3-8B`（Non-thinking 模式，`qwen3-8b-nothink`）与 `DeepSeek-R1-Distill-Llama-8B`（Thinking 模式，`deepseek-r1-distill-llama-8b`）在 `MMLU-Pro`（全 14 学科）上对比全部 8 种 VBL 预算分配策略的正式实验口径、摸底标定依据、24 GB GPU 显存适配方案与分阶段执行步骤。测试集 `test.jsonl` 仅用于最终 `--formal` 评测，严禁参与任何调参或选模。

---

## 1. 研究目标与八方法范围

在完全相同的题序、数据划分、生成协议、受限补答规则、评分口径和批次推理预算下，比较以下 8 种预算分配策略的最终正确率、无补答正确率、自然完成率、补答触发率、实际 Token 消耗与端到端运行成本：

| 类别 | 方法 ID | 观测需求 | 说明 |
|---|---|---|---|
| 免训练基线 | `fixed` | 无 | 批次内均分预算（正式测试强制均分） |
| 免训练基线 | `round_robin` | 无 | 按固定时间片 `quantum` 轮转续额（`capacity = 8`） |
| 初始状态预测 | `greedy_finish`、`knapsack_finish`、`greedy_gain` | `prompt_end`（4096 维 BF16） | 注册后观测 Prompt 末位状态一次 |
| 在线前缀预测 | `live_finish`、`live_correct`、`live_gain` | `prompt_end` + `committed_prefix` | 随已提交前缀动态观测并重调度（`capacity = 8`） |

---

## 2. 冻结的公共实验条件（双模型与八方法严格共享）

| 维度 | 冻结配置 | 对应文件 / 依据 |
|---|---|---|
| **上游数据集** | `TIGER-Lab/MMLU-Pro`（原始 `test.jsonl` 12,032 题，覆盖全部 **14 个学科**；每题实际选项数为 3–10，其中 10 选项占 83.0%） | `data/mmlu_pro/raw/test.jsonl`、`data/mmlu_pro/raw/upstream.json` |
| **数据版本与确定性划分** | `mmlu_pro` `v1`（由 [prepare_mmlu_pro.py](../../scripts/prepare_mmlu_pro.py) 按 14 学科比例分层无重叠切分，固定 `seed = 42`，0 丢弃、0 重复，SHA-256 冻结校验） | [mmlu_pro.json](../../configs/datasets/mmlu_pro.json)、[v1.manifest.json](../../configs/datasets/mmlu_pro/v1.manifest.json) |
| **五分区规模** | `train`: **2,000**、`validation`: **350**（按 `protocol.py` 自动切为 200 选模 + 150 独立回放）、`test`: **500**、`development`: **64**、`calibration`: **9,118** | 全部 14 学科在 `train` / `validation` / `test` 中严格按原比例分层 |
| **批次划分** | `batch_size = 16` | 测试集 500 题共 32 批（前 31 批各 16 题，末批 4 题），尾批预算按实际题数计算 |
| **推理后端（24 GB 适配）** | 补丁版 vLLM 0.31.0 V1 单卡同步 eager，`gpu_memory_utilization = 0.90`，`resident_capacity = 16` | [vllm-8b-24g.json](../../configs/backends/vllm-8b-24g.json)（独立于原有 48 GB 配置 `vllm-8b.json`） |
| **推理采样** | `temperature = 0.7`，`top_p = 0.95`，`ignore_eos = false`；正式评测随机种子 `[0, 1, 2]` | [reasoning.json](../../configs/sampling/reasoning.json) |
| **任务与补答协议** | 契约 `choice_abcdefghij@1`（支持 A–J，动态渲染每题实际 3–10 选项，兼容 `### Final Answer: X` 等 Markdown 标题与空标题后接答案写法）；补答 `guaranteed`、`max_tokens = 4`、`finalization_mode = constrained`（结构化枚举约束 A–J）、贪心解码、`finalize_on_policy_finish = true` | [choice_abcdefghij.json](../../configs/tasks/choice_abcdefghij.json)、[choice_reasoning.json](../../configs/workflows/choice_reasoning.json)、[choice.py](../../src/vbl_tasks/contracts/choice.py) |
| **评分协议** | `ChoiceScorer(method="choice_exact", choices=["A".."J"])`，全部 500 题入分母，在线评分与 `scripts/evaluate.py` 离线重评逐字节一致 | [choice_abcdefghij.json](../../configs/evaluation/choice_abcdefghij.json) |

---

## 3. 摸底实测结果与预算标定依据（140 题分层，14 学科 × 10 题）

在冻结配置前，使用 `TIGER-Lab/MMLU-Pro` 全 14 学科分层抽样的 140 题（`seed = 42`）分别对两套模型运行了无预算限制摸底与全档位截断补答评测，确认两个模型均具有显著的思考增益（克服了 CommonsenseQA 与 MBPP 的强补答基线问题）：

### 3.1 长度分布与总增益摘要

| 指标 | `qwen3-8b-nothink` (`cap = 1536`) | `deepseek-r1-distill-llama-8b` (`cap = 4096`) |
|---|---:|---:|
| **0-token 直接补答准确率** | **45.00%** (63/140) | **22.14%** (31/140) |
| **上限处最终准确率（含补答）** | **63.57%** (89/140) | **51.43%** (72/140) |
| **思考总增益（0-tok → cap）** | **+18.57 pp** | **+29.29 pp** |
| **上限处自然完成率** | **94.29%** (132/140) | **62.86%** (88/140) |
| **输出长度：均值 / P15 / P50 / P75 / P90** | `659` / `409` / `564` / `778` / `1074` | `2788` / `1083` / `2982` / `4096` / `4096` |
| **全划分最大 Prompt 长度**（`train / val / test`） | `1544` / `1133` / `1544` | `1274` / `1101` / `1179` |

### 3.2 各预算截断点实测曲线（含补答准确率 / 自然完成率）

- **`qwen3-8b-nothink`**：
  - `B=0`: `45.0%` (`0.0%`) → `B=128`: `45.7%` (`0.0%`) → **`B=256`: `48.6%` (`3.6%`)** → `B=384`: `54.3%` (`12.1%`) → **`B=512`: `57.1%` (`43.6%`)** → **`B=768`: `60.0%` (`74.3%`)** → `B=1024`: `61.4%` (`87.9%`) → `B=1536`: `63.6%` (`94.3%`)
  - 选定三档 **`256 / 512 / 768`**（均整除 `quantum = 64 / 128`，覆盖自然完成率 `3.6% / 43.6% / 74.3%`，并与 `math500/qwen3-8b-nothink` 网格完全对齐）。
- **`deepseek-r1-distill-llama-8b`**：
  - `B=0`: `22.1%` (`0.0%`) → `B=256`: `29.3%` (`0.0%`) → `B=512`: `35.0%` (`0.0%`) → `B=768`: `35.0%` (`1.4%`) → **`B=1024`: `38.6%` (`11.4%`)** → **`B=1536`: `46.4%` (`26.4%`)** → **`B=2048`: `43.6%` (`35.7%`)** → `B=4096`: `51.4%` (`62.9%`)
  - 推荐三档 **`1024 / 1536 / 2048`**（均整除 `quantum = 128 / 256`，命中自然完成率 `11.4% / 26.4% / 35.7%` 与陡峭增益区间；如需覆盖更紧预算也可改传 `512 1024 1536`）。

---

## 4. 双模型冻结参数总表

所有上限均已通过真实分词器与 `check_context` 校验，满足 `max_prompt + hard_cap + answer_reserve ≤ max_model_len`：

| 参数 | `qwen3-8b-nothink` | `deepseek-r1-distill-llama-8b` |
|---|---|---|
| **基础模型路径** | `models/llm/Qwen3-8B`（BF16） | `models/llm/DeepSeek-R1-Distill-Llama-8B`（BF16） |
| **模板开关 `chat_template_kwargs`** | `{"enable_thinking": false}` | 无（原生纯 Thinking） |
| **输出可见性协议 `output_protocol`** | `tagged`（`<think>` / `</think>`） | `tagged`（`<think>` / `</think>`） |
| **后端配置** | `vllm-8b-24g`（`gpu_memory_utilization = 0.90`, `resident_capacity = 16`） | `vllm-8b-24g`（`gpu_memory_utilization = 0.90`, `resident_capacity = 16`） |
| **上下文窗口 `runtime.max_model_len`** | **`4096`**（余量 `4096 - 1544 - 2048 ≈ 504`） | **`6144`**（余量 `6144 - 1274 - 4096 ≈ 774`） |
| **采集上限 `collection.hard_cap`** | `2048` | `4096` |
| **采集每题抽样 `samples_per_question`** | `8`（`2,350 × 8 = 18,800` 条轨迹，`seed = 1601`） | `4`（`2,350 × 4 = 9,400` 条轨迹，`seed = 1602`） |
| **预测器训练上限 `data.hard_cap`** | `2048` | `4096` |
| **Finish / Correct 训练抽样 & 步长** | `draws = 8`，`interval = 64`（32 格） | `draws = 4`，`interval = 128`（32 格） |
| **Gain 训练抽样 & 步长** | `draws = 4`，`interval = 128`（16 格） | `draws = 2`，`interval = 256`（16 格） |
| **预测器网络与优化超参** | `hidden_dim = 128`, `dropout = 0.1`, `lr = 3e-4`, `wd = 0.01`, `seeds = [0,1,2]`；初始头 `bs=128 / epochs=50 / patience=5`，Live 头 `bs=1024 / epochs=20 / patience=3` | 同左（全套对齐） |
| **分片策略并发限制 `capacity`** | `8`（适用于 `round_robin / greedy_finish / live_finish / live_correct / live_gain`） | `8`（适用于上述 5 个策略） |
| **正式评测单题上限 `reasoning_hard_cap`** | **`1536`** | **`4096`** |
| **正式评测预算档 `--budgets`** | **`256 512 768`** | **`1024 1536 2048`** |
| **正式评测单元数** | 8 方法 × 3 预算 × 3 种子 = **72 单元** | 8 方法 × 3 预算 × 3 种子 = **72 单元** |
| **实验配置目录** | [experiments/mmlu_pro/qwen3-8b-nothink](../../experiments/mmlu_pro/qwen3-8b-nothink/main.json) | [experiments/mmlu_pro/deepseek-r1-distill-llama-8b](../../experiments/mmlu_pro/deepseek-r1-distill-llama-8b/main.json) |
| **Predictor 配置** | `configs/predictors/*/qwen3-8b-nothink-mmlu_pro.json` | `configs/predictors/*/deepseek-r1-distill-llama-8b-mmlu_pro.json` |

---

## 5. 24 GB GPU 显存适配机制与资源预算

### 5.1 已落地的 4 项 24 GB 显存防 OOM 机制（对 48 GB 机器零负面影响）

1. **高利用率独立后端配置（[vllm-8b-24g.json](../../configs/backends/vllm-8b-24g.json)）**：将 `gpu_memory_utilization` 设为 `0.90`（24 GB 实可用约 23.6 GiB → 约 21.2 GiB 给 vLLM）。扣除模型权重（Qwen3-8B `15.5 GiB` / DS-Llama-8B `15.25 GiB`）与 eager 模式激活（`~1.3–1.5 GiB`），仍保留 **~4.3–4.7 GiB KV Cache**（Qwen3 约 **3.0 万 tokens**、DS-Llama 约 **3.85 万 tokens**）。
2. **分片策略并发上限 `capacity = 8`**：在 `main.json` 中对全部 5 个分片/滚动策略显式限制驻留并发为 `8`，将 Stage 3 在线 KV Cache 峰值减半至 `~1.5–2.5 GiB`。
3. **Stage 2 隐状态提取自动微批（[hidden.py](../../src/vbl_policies/common/hidden.py)）**：`hidden_rows` 在检测到单卡显存 `< 30 GiB` 时自动按 padded tokens `<= 4096` 对序列分块前向再按原顺序拼回（也可通过环境变量 `VBL_HIDDEN_MAX_TOKENS` 显式覆盖，如设为 `0` 关闭或设更小值），将 Stage 2 特征提取峰值显存从 `22–26 GiB` 稳压至 `~16–17 GiB`；在 48 GB 机器上保持原整批路径不动。
4. **vLLM 退出显存即时回收（[vllm.py](../../src/vbl/backends/vllm.py#L309-L319) & [hidden.py](../../src/vbl_policies/common/hidden.py)）**：在 `VBLBackend.shutdown()` 与 `load_backbone()` 入口调用 `gc.collect()` 和 `torch.cuda.empty_cache()`，避免 `greedy_gain` / `live_gain` 在同一进程从 vLLM 切换至 HF `AutoModel` 时发生缓存叠加 OOM。

### 5.2 磁盘与单卡（24 GB GPU）耗时预估

| 指标 | `qwen3-8b-nothink` | `deepseek-r1-distill-llama-8b` |
|---|---|---|
| **Stage 1：共享轨迹采集**（`--engine native --memory 0.90`） | ~2.0–2.5 小时（`--sequences 32`，18,800 条） | ~4.5–6.0 小时（`--sequences 24`，9,400 条） |
| **Stage 2：6 个 Predictor 训练**（补答仅 4 tok、无沙箱） | ~5–7 小时 | ~6–9 小时 |
| **Stage 3：正式 72 单元评测**（`test = 500`） | ~14–19 小时（`256/512/768`） | ~45–60 小时（`1024/1536/2048`） |
| **合计耗时（单卡 24 GB）** | **~21–28 小时（~1 天）** | **~55–75 小时（~2.5–3 天）** |
| **磁盘占用**（特征缓存 + 轨迹 + 评测结果） | ~4.5–5.5 GiB | ~5.0–6.5 GiB |

---

## 6. 换机部署与标准分阶段执行流程

在目标 24 GB 机器上拉取分支并准备好 `models/llm/{Qwen3-8B,DeepSeek-R1-Distill-Llama-8B}` 与 `data/mmlu_pro/raw/test.jsonl` 后，在仓库根目录按以下流程执行：

### Step 0：确定性重建并校验 `mmlu_pro` v1 数据划分（只需执行一次）

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_mmlu_pro.py
# 若目标目录 data/mmlu_pro/processed/v1 已完整拷贝过来，此步骤可跳过，直接核验分区：
PYTHONPATH=src .venv/bin/python -m vbl_experiments.partitions \
  --config experiments/mmlu_pro/qwen3-8b-nothink/main.json
```

### 公共环境变量与模型切换

```bash
# 选择要跑的模型（二选一）：
# 1) Qwen3-8B-NoThink（建议先跑）
MODEL=qwen3-8b-nothink
BUDGETS="256 512 768"
COLLECT_SEQS=32

# 2) DeepSeek-R1-Distill-Llama-8B（第二轮）
# MODEL=deepseek-r1-distill-llama-8b
# BUDGETS="1024 1536 2048"
# COLLECT_SEQS=24

X="experiments/mmlu_pro/$MODEL"
PY=".venv/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
```

### Step A：Stage 1 共享原始轨迹采集

```bash
# 1. 预检配置与清单
PYTHONPATH=src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.90 --sequences "$COLLECT_SEQS" --check

# 2. 正式采集（支持中断后原命令断点续采）
PYTHONPATH=src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.90 --sequences "$COLLECT_SEQS"
```

### Step B：Stage 2 训练 6 个预测器 + Gate 2C 预检

```bash
for method in greedy_finish knapsack_finish live_finish live_correct greedy_gain live_gain; do
  echo "=== Training $MODEL / $method ==="
  PYTHONPATH=.deps/vllm:src "$PY" scripts/train.py --config "$X/train/$method.json"
done

# Gate 2C：确认 6 个预测器全部就绪并通过指纹校验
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

> 若中途意外中断，使用**完全相同的命令追加 `--resume`** 即可自动跳过已完成单元并续跑。

### Step D：Stage 4 官方汇总与独立离线重评验收

```bash
# 1. 汇总主表与指标拆解
PYTHONPATH=src "$PY" -m tools.analysis.summarize "$OUT" --output "$OUT-summary"

# 2. 8/8 方法离线重评抽验（不加载 GPU，核验与在线评分逐字节一致）
FIRST_BUDGET="${BUDGETS%% *}"
for method in fixed round_robin greedy_finish knapsack_finish greedy_gain live_finish live_correct live_gain; do
  PYTHONPATH=src "$PY" scripts/evaluate.py \
    --config "$X/main.json" \
    --cell "$OUT/runs/$method/budget-$FIRST_BUDGET/seed-0" \
    --output "/tmp/vbl-rescore-mmlu_pro-$MODEL-$method"
done
```

---

## 7. 正式发布前核对清单

- [ ] 核对 `prepare_mmlu_pro.py` 校验通过，5 个分区无重叠且 `training_identity` 与 [v1.manifest.json](../../configs/datasets/mmlu_pro/v1.manifest.json) 一致。
- [ ] 核对 `$OUT/completed.json` 与全部 72 个单元各自的 `completed.json` 完整无缺，无未清理的 `incomplete/` 目录。
- [ ] 核对 `manifest.json` 中 6 个学习型方法共享同一 `source_sha256`，且 8 个方法共享同一 `sample_order`、采样参数、补答协议与评分器。
- [ ] 核对 8/8 离线重评的 `scores.jsonl` 与 `evaluation_summary.json` 与在线结果逐字节一致。
