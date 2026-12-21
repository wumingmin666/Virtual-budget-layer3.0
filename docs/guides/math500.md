# Qwen3-8B 在 MATH-500 上的八方法正式实验方案与执行手册

本文档冻结 `Qwen/Qwen3-8B`（支持 Non-thinking 与 Thinking 双模式）在 `MATH-500` 数据集上对比全部 8 种 VBL 预算分配策略的正式实验口径、参数设置、资源预算与分阶段执行步骤。正式运行前须确保所有条件保持一致，测试集 `test.jsonl` 仅用于最终 `--formal` 评测，严禁参与任何调参或选模。

---

## 1. 研究目标与八方法范围

在完全相同的题序、基础模型、生成协议、补答规则、评分口径和批次推理预算下，比较以下 8 种预算分配策略的最终正确率、自然完成率、补答触发率、实际 Token 消耗与端到端运行成本：

| 类别 | 方法 ID | 观测需求 | 说明 |
|---|---|---|---|
| 免训练基线 | `fixed` | 无 | 批次内均分预算（正式测试强制均分） |
| 免训练基线 | `round_robin` | 无 | 按固定时间片 `quantum` 轮转续额 |
| 初始状态预测 | `greedy_finish`、`knapsack_finish`、`greedy_gain` | `prompt_end`（4096 维 BF16） | 注册后观测 Prompt 末位状态一次 |
| 在线前缀预测 | `live_finish`、`live_correct`、`live_gain` | `prompt_end` + `committed_prefix` | 随已提交前缀动态观测并重调度 |

---

## 2. 冻结的公共实验条件（所有方法严格共享）

| 维度 | 冻结配置 | 对应文件 / 依据 |
|---|---|---|
| **基础权重** | `models/llm/Qwen3-8B`（HF revision `b968826d9c46dd6066d109eabc6255188de91218`，BF16，4096 维 `Qwen3ForCausalLM`） | [qwen3-8b-nothink.json](../../configs/models/qwen3-8b-nothink.json)、[qwen3-8b.json](../../configs/models/qwen3-8b.json) |
| **数据集版本** | `math500` `v1`（由 [prepare_math500.py](../../scripts/prepare_math500.py) 确定性生成并校验 SHA-256） | [math500.json](../../configs/datasets/math500.json)、[v1.manifest.json](../../configs/datasets/math500/v1.manifest.json) |
| **数据分区** | `train`: 6,000、`validation`: 700（按 `protocol.py` 自动切为 400 选模 + 300 独立回放）、`development`: 64、`calibration`: 733、`test`: 500 | 上游 `HuggingFaceH4/MATH-500`（`test` 500 题）与去重清洗后的 `EleutherAI/hendrycks_math`（`train` 7,497 题） |
| **批次划分** | `batch_size = 16` | 测试集 500 题共 32 批（前 31 批各 16 题，末批 4 题），尾批预算按实际题数计算 |
| **推理后端** | 补丁版 vLLM 0.31.0 V1 单卡同步 eager，`gpu_memory_utilization = 0.75`，`resident_capacity = 16` | [vllm-8b.json](../../configs/backends/vllm-8b.json)（已通过 12/12 L3 V1 隐藏状态对齐与恢复验收） |
| **推理采样** | `temperature = 0.7`，`top_p = 0.95`，`ignore_eos = false`；正式评测随机种子 `[0, 1, 2]` | [reasoning.json](../../configs/sampling/reasoning.json) |
| **任务与补答** | 契约 `math_boxed@1`；补答 `guaranteed`、`max_tokens = 64`、`prompt_only`、贪心解码、`finalize_on_policy_finish = true` | [math_boxed.json](../../configs/tasks/math_boxed.json)、[math_reasoning.json](../../configs/workflows/math_reasoning.json) |
| **评分协议** | `MathScorer(method="math_equivalence", symbolic_backend="math_verify")`（需在运行环境中额外安装 `math-verify==0.9.0`，超时 5s；未安装时自动回退至 `sympy`） | [math.json](../../configs/evaluation/math.json)；全部 500 题入分母，在线评分与 `scripts/evaluate.py` 离线重评逐字节一致 |

---

## 3. 两套模式的冻结参数总表（最终执行配置）

依据 `train.jsonl` 前 32 道分层题（每题 2 次采样）的真实长度分布探测结果确定基础网格，并在 Gain 补答探测环节采用方案 2 压缩网格（`nothink` 4 抽样 × 128 步长、`thinking` 3 抽样 × 256 步长，兼顾精度与单卡训练耗时），所有长度满足 `最长 Prompt(1687) + 上限 + 补答预留(86) ≤ max_model_len`：

| 参数 | `qwen3-8b-nothink`（Non-thinking，优先执行） | `qwen3-8b`（Thinking，第二轮执行） |
|---|---|---|
| **模板开关** | `chat_template_kwargs: {"enable_thinking": false}` | `chat_template_kwargs: {"enable_thinking": true}` |
| **输出可见性** | `tagged`（`<think>` / `</think>`） | `tagged`（`<think>` / `</think>`） |
| **实测长度参考** | 均值 712、P50=514、P75=889、P90=1463、2048 处自然 EOS 95.3% | 均值 3987、P25=2449、P50=3830、P75=5993、6144 处自然 EOS 76.6% |
| **引擎上下文 `max_model_len`** | `4096` | `8192` |
| **原始采集上限 `collection.hard_cap`** | `2048` | `6144` |
| **每题采集抽样数 `samples_per_question`** | `8`（共 53,600 条轨迹；`greedy_gain` / `live_gain` 私有训练截取前 `4` 次抽样） | `6`（共 40,200 条轨迹；`greedy_gain` / `live_gain` 私有训练截取前 `3` 次抽样） |
| **预测器训练上限 `data.hard_cap`** | `2048` | `4096` |
| **预测间隔 `interval` / 滚动时间片 `quantum`** | Finish / LiveCorrect / RR：`64`（32 格）；`greedy_gain` / `live_gain`：`128`（16 格） | Finish / LiveCorrect / RR：`128`（32 格）；`greedy_gain` / `live_gain`：`256`（16 格） |
| **正式单题上限 `reasoning_hard_cap`** | `1536` | `4096` |
| **正式评测预算档 `--budgets`** | **`256 512 768`** | **`1024 2048 3072`** |
| **正式评测单元数** | 8 方法 × 3 预算 × 3 种子 = **72 单元** | 8 方法 × 3 预算 × 3 种子 = **72 单元** |
| **实验目录** | [experiments/math500/qwen3-8b-nothink](../../experiments/math500/qwen3-8b-nothink/main.json) | [experiments/math500/qwen3-8b](../../experiments/math500/qwen3-8b/main.json) |

---

## 4. 磁盘占用计算明细与单卡 RTX 4090 耗时预算

### 4.1 磁盘占用为什么达到数十 GB？（精确公式）

按 [prefix_states.py](../../src/vbl_policies/common/prefix_states.py) 的落盘格式，磁盘占用的 **90% 以上来自 3 个 Live 方法各自的离线前缀隐藏状态缓存（`artifacts/features/.../*.bf16`）**：

- 单条前缀向量的精确字节数：`4096 维 × 2 字节 (BF16) = 8,192 字节 = 8 KiB / 行`
- 单条长度为 $L$ 的轨迹产生的前缀行数：$\lceil \min(L, \text{pred\_cap}) / \text{interval} \rceil$
- 按[公平对比规范](algorithm-development.md)“禁止跨方法复用特征缓存”，`live_finish`、`live_correct`、`live_gain` 各自保存一份独立 `.bf16` 缓存（`× 3`）
- 其余文件占用很小：3 个初始预测方法每题仅存 1 行向量（约 50 MiB/方法）；6 个训练好的预测头 `head.safetensors` 每个仅约 2 MiB。

| 产物目录 | `qwen3-8b-nothink`（实测） | `qwen3-8b` Thinking（预估） | 正式推理是否必需 |
|---|---:|---:|---|
| `artifacts/features/`（3 个 Live 方法 `.bf16`） | **11.5 GiB**（`live_finish` 5.1G + `live_correct` 5.1G + `live_gain` 1.3G） | ~19–22 GiB | 否（仅训练/回放缓存） |
| `artifacts/features/`（3 个初始方法 `.bf16`） | **0.15 GiB**（各 51 MiB） | ~0.15 GiB | 否 |
| `artifacts/trajectories/`（共享原始 JSONL） | **0.33 GiB**（53,600 条） | ~1.5–2.0 GiB（40,200 条） | 否（仅训练/重派生） |
| `artifacts/derived/`（补答探测与标签缓存） | **0.05 GiB** | ~0.1 GiB | 否 |
| `artifacts/predictors/`（6 个发布预测头） | **0.02 GiB**（23 MiB） | ~0.02 GiB | **是** |
| `results/experiments/`（72 单元正式结果，`decision` 级） | **0.61 GiB** | ~1.0–1.5 GiB | **是** |
| **合计** | **~12.7 GiB** | **~22–26 GiB** | 两套合计约 **35–39 GiB** |

### 4.2 单张 RTX 4090（48 GB）各阶段耗时参考

| 阶段 | `qwen3-8b-nothink`（实测） | `qwen3-8b` Thinking（推算） |
|---|---|---|
| Step A：原生引擎共享采集（`--engine native --memory 0.85 --sequences 256`） | **8.6 小时**（53,600 条，42.31M Token） | ~28–34 小时 |
| Step B1：4 个无补答探测方法训练（`greedy_finish`/`knapsack_finish`/`live_finish`/`live_correct`） | **8.0 小时**（前两者各 6.5m，后两者各 ~3.8h） | ~12–16 小时 |
| Step B2：2 个补答探测方法训练（`greedy_gain` + `live_gain`，方案 2 网格） | **18.8 小时**（`greedy_gain` 8.4h + `live_gain` 10.4h） | ~22–28 小时 |
| Step C：正式 `--formal` 测试（72 单元，`--record-level decision`） | **23.1 小时**（83,246s） | ~45–60 小时 |
| **总计** | **~58.5 小时（已全量完成并验收）** | ~107–138 小时 |

---

## 5. 标准分阶段执行流程

所有命令均在仓库根目录 `/root/autodl-tmp/VBL-experiment/Virtual-budget-layer3.0` 执行。**强烈建议按顺序先完整跑完 `qwen3-8b-nothink`，验收产出主表后再启动 `qwen3-8b`（Thinking）。**

```bash
# 选择本次要跑的模式（二选一）：
# 1) Non-thinking（先跑）
MODEL=qwen3-8b-nothink
BUDGETS="256 512 768"

# 2) Thinking（第二轮）
# MODEL=qwen3-8b
# BUDGETS="1024 2048 3072"

X="experiments/math500/$MODEL"
PY=".venv/bin/python"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
```

### Step A：共享原始轨迹采集（独立原生 vLLM 进程提速）

先做 `--check` 预检，再使用未打补丁的 `.deps/vllm-clean` 和 `--engine native`（开启 Prefix Caching，比 `vbl` 引擎快 5–8 倍，且保留相同 EOS 集合与精确 Token IDs）：

```bash
# 1. 预检配置与数据清单
PYTHONPATH=.deps/vllm-clean:src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.85 --sequences 256 --check

# 2. 正式采集（支持中断后用完全相同命令续采未完成分片）
PYTHONPATH=.deps/vllm-clean:src "$PY" scripts/collect.py \
  --config "$X/collect.json" --engine native --memory 0.85 --sequences 256
```

完成后确认 `artifacts/trajectories/math500/$MODEL/final-v1/manifest.json` 已发布。

### Step B：独立训练 6 个预测器

切换回补丁版 `.deps/vllm`，依次训练 6 个预测器（建议先训 4 个耗时短的方法，再训 `greedy_gain` 与 `live_gain`）：

```bash
for method in greedy_finish knapsack_finish live_finish live_correct greedy_gain live_gain; do
  echo "=== Training $MODEL / $method ==="
  PYTHONPATH=.deps/vllm:src "$PY" scripts/train.py --config "$X/train/$method.json"
done
```

训练完成后用 `--preview` 和 `--formal --check` 确认全部 6 个预测器均显示 `present` 且通过来源/模型/特征指纹核验：

```bash
PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" --budgets $BUDGETS --formal --preview
PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" --budgets $BUDGETS --formal --check
```

### Step C：正式 8 方法评测（`--formal`）

指定显式输出目录以便中途意外中断时使用 `--resume` 无缝续跑：

```bash
OUT="results/experiments/math500/$MODEL/formal-v1"
PYTHONPATH=.deps/vllm:src "$PY" scripts/run.py \
  --config "$X/main.json" \
  --budgets $BUDGETS \
  --formal \
  --record-level decision \
  --output "$OUT"
```

> 若中途中断，使用**完全相同的命令加上 `--resume`** 即可自动跳过已完成且校验通过的单元、将残缺单元移入 `incomplete/` 后重跑。

### Step D：汇总主表与独立离线重评验收

```bash
# 1. 生成跨方法汇总报表与 CSV（含正确率、自然 EOS、补答、推理实耗/余额与耗时拆解）
PYTHONPATH=src "$PY" -m tools.analysis.summarize "$OUT" --output "$OUT-report"

# 2. 独立离线重评抽验（不加载 GPU / 模型，核对与在线评分逐字节一致）
FIRST_BUDGET="${BUDGETS%% *}"
for method in fixed round_robin greedy_finish knapsack_finish greedy_gain live_finish live_correct live_gain; do
  PYTHONPATH=src "$PY" scripts/evaluate.py \
    --config "$X/main.json" \
    --cell "$OUT/runs/$method/budget-$FIRST_BUDGET/seed-0" \
    --output "/tmp/vbl-rescore-$MODEL-$method"
done
```

---

## 6. 后续扩展与正式发布前核对清单

- **增量补采更多抽样数（可选）**：若需在方案 1 完成后把 `samples_per_question` 从 `8`（或 `6`）扩充到 `20`，无需重采已有轨迹——新建 `collect-v2.json` 指定 `"parent_version": "final-v1"` 和 `"version": "final-v2"` 即可增量补采剩余抽样。
- **正式发布前核对清单**：
  - [ ] 运行 `PYTHONPATH=src .venv/bin/python -m vbl_experiments.partitions --config "$X/main.json"`，确认 5 个分区无重叠且 `training_identity` 与清单一致。
  - [ ] 核对 `$OUT/completed.json` 与 72 个单元各自的 `completed.json` 全部齐全、无未修复 `incomplete/` 残片。
  - [ ] 核对 `manifest.json` 中 6 个学习型方法共享同一 `source_sha256`、所有方法共享同一 `sample_order` 与公共采样/补答/评分条件。
  - [ ] 核对独立离线重评与在线 `evaluation_summary.json`、`scores.jsonl` 逐字节一致。
  - [ ] 清理 `/tmp/vbl-rescore-*` 临时重评目录，保留持久目录 `artifacts/predictors/` 与 `results/experiments/`。
