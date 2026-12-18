# LiveFinish · 动态完成优先

[方法目录](README.md) · [单模型观测架构](../architecture/single-model-hidden-state.md) · [实验指南](../guides/experiments.md)

## 1. 方法概述

LiveFinish 在每轮分配前估计每道题还需要多少 Token 才能自然结束。即使两题都已生成 128 个 Token，一题可能正在列方程，另一题已经在总结答案。当前前缀的 Hidden State 可以给这两题不同的完成概率。

| 属性 | LiveFinish |
|---|---|
| 标识与入口 | `live_finish` · `LiveFinishPolicy` 为每个批次创建独立会话 |
| 预测时机 | 初始 Prefill 后，以及一轮结束时已提交长度发生变化的可行请求 |
| 分配 | 用多选背包规划未来跨度，每题本轮最多发一个时间片，提前结束的余额回池 |

[KnapsackFinish](knapsack_finish.md) 根据开局分布一次确定配额。[GreedyFinish](greedy_finish.md) 缓存开局分布，按存活条件和单位成本收益续额。LiveFinish 在相同问题的不同推理路径上重新预测，分配依据是整批候选方案的总完成概率。

## 2. 问题定义与优化目标

设 `Pᵢ` 为实际输入长度，`aᵢ` 为已提交的推理 Token 数，`Cᵢ` 为单题硬上限，`U` 为推理池当前未分配的余额。预测窗口为 `W`，授权时间片为 `Q`，策略槽位数为 `K`。默认 `W=16`、`Q=16`、`K=32`、`Cᵢ=256`。

对仍在推理的请求，令 $s_{i,a}$ 表示实际 Prompt、Query 和已经提交的前 $a$ 个输出。$R_i$ 是从这里继续生成到首次自然 EOS 所需的 Token 数，含 EOS 本身。完成曲线为

$$
F_{i,a}(h)=P(R_i\le h\mid s_{i,a}),\qquad F_{i,a}(0)=0.
$$

每题可选跨度为 $H_i=\{0,W,2W,\ldots,W\lfloor\min(C_i-a_i,U)/W\rfloor\}$。在当前快照上求解

$$
\max_{h_i\in H_i}\sum_i F_{i,a_i}(h_i)
\qquad \text{满足}\quad \sum_i h_i\le U .
$$

目标是当前计划下的期望自然完成数。实际执行中只落实首片，随后会获得新信息并重新规划。自然 EOS、符合 Answer Contract、最终答对是三个独立指标。自然 EOS 仍可能触发补答。参考答案和评分只出现在离线评价中，补答由 Workflow 使用单独的预算执行。

## 3. 预算分配算法

### 3.1 轮次与观测

一轮内存在未花完的授权或在途许可时，策略等待。等全部时间片用完或提前结束后，从同一快照选择开放、未被 Hold、未达到上限的请求。只对至少还能推理一窗的请求读取特征。

`observations(context)` 声明需要的 `FeatureRequest(query_id, expected_consumed)`。`decide(context)` 核对行顺序和绝对位置，批量调用预测头。每个会话只保存当前长度对应的完整累计曲线。等待期间已生成长度不变，其他题可能释放或花费额度，所以每轮都要用新余额重新裁剪。候选中概率未达到 1 的部分保持原值。

### 3.2 如何从规划得到授权

1. 按批内顺序逐题做动态规划。以精确成本为键，保存最高总价值以及对应的跨度组合。某题更长但没有增值的选项可删除。
2. 总价值相同时选总成本更低的方案。总成本也相同时优先使批内靠前的题获得较长跨度。
3. 仅对 `hᵢ > 0` 的题排序。先按 `Fᵢ(hᵢ)` 降序，再按 `hᵢ` 升序，最后按批内注册顺序。取前 `K` 题，每题授权 `min(Q, hᵢ, Cᵢ−aᵢ, 当前可用余额)`。例如预测窗口 16、时间片 32、规划跨度 16 时只发 16。
4. 未获授权的题保持等待，下一轮仍可竞争。提前 EOS 自动归还未花完的授权。若没有任何可发放的正价值项，发出 `Finish(Reason.POLICY)`。`below_grid` 表示没有完整窗口，`no_positive_gain` 表示完整窗口的预测值全为零。整池已耗尽则沿用 Runner 的预算结束路径。
5. Runner 检查控制版本、池代次、事件游标和已提交长度。冲突时丢弃本轮提案，按新快照重算。相同已提交前缀的曲线仍然有效。行错位、缺失、非有限或非单调曲线会导致失败。

```text
等到本轮没有在途或剩余额度
对可行的每个请求 i
    如果当前长度没有预测曲线，读取后端向量并调用生存预测头
    根据单题余量和当前余额取完整窗口，另加 (0, 0)
plan = 多选背包(本轮曲线, U)
selected = 正跨度项按完成概率、跨度和批内顺序排序后的前 K 项
原子提交每题最多一个时间片，或在无可行正值时结束
```

设候选题数为 `N`、每题最多 `M` 个正跨度、预算网格数为 `B=⌊U/W⌋`。求解器最多检查 `O(NBM)` 次转移，排序为 `O(N log N)`。当前 Python 实现为稳定裁决保存跨度元组，复制或比较长元组最多再花 `O(N)`，滚动状态最多保存 `O(BN)` 个跨度。预测缓存为 `O(NM)`。槽位只限制本轮发放数。滚动决策不保证整段生成过程的全局最优。

## 4. Predictor 设计

### 当前 Hidden State 的位置

采用 `post_norm_last_valid_bf16_v1`，即基础模型最后一层最终归一化之后、词表投影之前的最后一个有效向量。位置从 0 开始。

| 已提交 | 向量位置 | 该位置可用于采样 |
|---|---|---|
| 0 | `P−1`，真实模板输入末位 | 第 1 个输出 Token |
| 16 | `P+15`，已读入第 16 个输出 | 第 17 个输出 Token |
| `a` | `P+a−1` | 第 `a+1` 个输出 Token |

产生第 16 个 Token 的那次采样只读到了第 15 个 Token。决策前需要后端再读入第 16 个。首轮允许先做零授权 Prefill，观察本身不消费输出额度。等待请求的待采样向量和 KV 由后端保管，续额后从同一请求恢复。策略不持有后端张量，不开启 `track_prefixes`，也不创建独立 Encoder。

### 生存预测头

冻结 Qwen2.5-1.5B-Instruct。输入为 1,536 维 BF16 向量，预测头在 CPU 上用 FP32 执行 `Linear(1536,128) → GELU → Dropout(0.1) → Linear(128,16)`，共 198,800 个可训练参数。推断关闭 Dropout。

第 `k` 个 logit 经 Sigmoid 得到条件结束概率 $q_k=P((k-1)W<R\le kW\mid R>(k-1)W,s_a)$。从同一个前缀一次预测全部窗口，通过生存概率计算累计曲线

$$
F_a(mW)=1-\prod_{k=1}^{m}(1-q_k).
$$

例如 `q₁=0.20`、`q₂=0.50`，追加 32 Token 的完成概率为 `1−0.80×0.50=0.60`。实现累计对数生存概率，并用 `expm1` 减小小概率的舍入损失。当前状态已包含存活至 `a` 的信息，无需再按起点的存活概率归一化。

## 5. Predictor 训练

### 5.1 数据和特征

[训练配置](../../configs/predictors/live_finish/qwen2.5-1.5b-instruct.json)指定选取范围，题目划分沿用公共 GSM8K 清单。正式配置为训练 6,000 题、验证 700 题。验证 ID 排序后前 400 题选模，后 300 题预留回放。每题 20 条独立采样轨迹，共 134,000 条。每条轨迹只采一次完整推理，中间状态沿用本轨迹后续结果。温度 0.7，top_p 0.95，公共根种子 1301，单题最多 256 Token，遇 EOS 停止。采集不补答、不评分。

每题保留实际 Prompt IDs。每条轨迹保留采样种子、生成 IDs、长度和自然 EOS 标记。采集异常不能当成正常截断。训练只处理训练题和选模题。离线用冻结模型做右填充、带掩码的因果前向，在 `a=0,16,…,240` 中取所有严格小于轨迹长度的位置。取值为 `P+a−1`，不读入未来 Token。每条轨迹最多贡献 16 个前缀，起点按 20 条后续结果分别参与损失。

特征按轨迹和位置顺序写入方法私有的 BF16 文件，用内存映射按批读取。缓存键覆盖模型、来源清单、分区、特征协议、间隔和宽度，读取时核对文件大小与 SHA-256。只有离线提取进程加载 Transformers 基础模型。

### 5.2 标签与损失

[公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)控制库容量和根种子。[训练入口](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_finish/train.json)的 `trajectory_version` 默认选择 `raw-v1`，`version` 默认发布 `study-1`。本方法通过 `data.draws_per_question` 和 `data.hard_cap` 选取每题前 20 条、每条最多 256 Token。已有相同原始库时跳过采集，直接执行训练。`--prepare-only` 只准备本方法的数据。详见[共享轨迹使用指南](../guides/shared-trajectories.md)。生存监督由轨迹的实际长度和 EOS 即时计算，无需保存额外评分文件。修改间隔、可见长度或条数会重新准备前缀缓存。

| 已生成 | 最终观测 | 从当前状态起的有效窗口标签 |
|---:|---|---|
| 128 | 第 166 个 Token 自然 EOS | `0, 0, 1`，其后忽略 |
| 192 | 恰在第 256 个 Token 自然 EOS | `0, 0, 0, 1` |
| 192 | 到 256 仍未 EOS | `0, 0, 0, 0`，右删失 |
| 240 | 到 256 仍未 EOS | `0`，右删失 |

令 `r` 为该前缀到观测终点的距离。第 `k` 窗只在 `(k−1)W < r` 时进入损失。若自然 EOS 且 `r ≤ kW`，该有效窗口标 1，其余有效窗口标 0。对每个前缀的有效窗二元交叉熵求和，再对批内前缀平均。这等价于离散生存模型的负对数似然。截断只说明在可观察范围内未结束。

### 5.3 优化与选模

按前缀打乱，每批 1,024 个状态。使用 AdamW，学习率 `3e-4`，权重衰减 `0.01`，最多 20 轮，连续 3 轮未改善就停止。种子 0、1、2 在本方法的同一批特征上独立训练。

对每个选模前缀，在所有 `h≤256−a` 的完整端点上，计算 `(Fₐ(h)−是否已在 h 内自然结束)²` 的平均值，再对前缀平均，得到 Brier 分数。已观测到 EOS 时，其后可见端点的累计标签均为 1。选择 Brier 最小的轮次和种子，持平时选负对数似然更低者。保存入选权重、各种子的最佳轮次和按已生成长度与追加跨度分组的校准统计。较长轨迹贡献更多前缀，统计不确定性仍需按题分组。

## 6. 完整计算示例

以下示例对应[可控曲线测试](../../tests/policies/test_live_finish.py)。总额 64，两题上限均为 64，`W=Q=16`，`K=1`。A 的起始曲线为 `[0.9,0.9,0.9,0.9]`，生成后为 `[0.7,0.7,0.7,0.7]`。B 的曲线始终为 `[0.8,0.8,0.8,0.8]`。每条曲线在第一个窗口后都没有增值，所以多给同一题不会提高计划价值。

| 轮 | 余额 | 更新的前缀 | 计划 A / B | 实际授权 | 消费与回收 | 新余额 |
|---:|---:|---|---|---|---|---:|
| 1 | 64 | A₀、B₀ | 16 / 16 | A 16 | A 用满 | 48 |
| 2 | 48 | A₁₆ | 16 / 16 | B 16 | B 在第 10 个 Token 自然 EOS，退回 6 | 38 |
| 3 | 38 | 无 | 16 / 已结束 | A 16 | A 从第 17 个 Token 继续，用满 | 22 |
| 4 | 22 | A₃₂ | 16 / 已结束 | A 16 | A 用满 | 6 |
| 5 | 6 | 无 | 0 / 已结束 | 无 | 不足一窗，结束 A | 6 |

第一轮总价值为 `0.9+0.8=1.7`，只有一个槽位，A 先行。第二轮 B 的 0.8 高于 A 的 0.7，A 暂停。第三轮无需重新读取 A。最终消费 `48+10=58`，余额为 6。关闭策略缓存后预测行数从 4 增至 6，计划和执行结果一致。

## 7. 代码结构与使用方法

| 入口 | 职责 |
|---|---|
| [工厂](../../src/vbl_policies/live_finish/factory.py)、[协议](../../src/vbl_policies/live_finish/protocol.py) | 检查预测分布、执行环境和覆盖范围。统一实验入口另验模型指纹和权重归属 |
| [策略](../../src/vbl_policies/live_finish/policy.py)、[滚动调度](../../src/vbl_policies/common/rolling.py)、[求解器](../../src/vbl_policies/common/optimization.py) | 声明观测、管理批内曲线、生成网格、求解与授权 |
| [网络](../../src/vbl_policies/live_finish/predictor/model.py)、[推断](../../src/vbl_policies/live_finish/predictor/inference.py) | 读取并校验生存预测头、计算累计曲线 |
| [准备](../../src/vbl_policies/live_finish/training/__init__.py)、[前缀提取](../../src/vbl_policies/common/prefix_states.py)、[训练器](../../src/vbl_policies/live_finish/training/trainer.py) | 选取共享轨迹并核对题序，提取边界状态，训练和选模 |
| [逐轮分析](../../tools/policies/live_finish/rounds.py) | 可选离线工具，从 Decision 或 Trace 单元导出每题决策和最终评分 |

### 7.1 环境与正式入口

从项目根目录运行。先按[后端指南](../guides/backend.md#5-在同一请求上读取隐藏状态)准备补丁版 vLLM 和对应模型。以下为正式命令。

```bash
export PYTHONPATH=.deps/vllm:src HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_USE_FLASHINFER_SAMPLER=0
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
lf="$x/live_finish"
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl
"$py" scripts/train.py --config "$lf/train.json"
"$py" scripts/run.py --config "$lf/run.json" --formal --check
"$py" scripts/run.py --config "$lf/run.json" --formal --record-level decision
```

[运行矩阵](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_finish/run.json)包括 LiveFinish、RoundRobin 和 Fixed。默认版本 `study-1`。部署需要同一版本的 `predictor.json` 和 `head.safetensors`，选模记录在 `selection.json`。旧 Token 统计预测头及缺少生成 IDs 的轨迹不能使用。平均预算 128 和 192 共用权重。可以降低推理硬上限，尾部非整窗不预测。超过训练覆盖范围、修改模型、模板、推理采样或网格时要匹配相应训练产物。

### 7.2 调整调度与诊断

在实验副本的 `methods` 中设置以下条目即可单独测试 32 Token 时间片。`quantum` 必须是预测窗口的正整数倍。`capacity` 限制当轮授权题数，等待请求仍占用后端驻留容量。

```json
{"policy":"live_finish","predictor_version":"study-1","options":{"quantum":32,"capacity":32}}
```

默认 `cache_predictions=true`。关闭后会重新请求每个可行前缀，后端仍可命中待采样向量。`basic` 只保留汇总。`decision` 或 `trace` 记录轮次，`planned` 是规划跨度，`grants` 需与成功的 `plan_applied` 对照。补答和评分在本批推理结束后产生。

## 8. 实验验证与局限性

应验证初始 Prefill、边界位置、缓存开关、暂停恢复与尾额处理。离线 Transformers 和在线 vLLM 的数值差异可能影响接近并列的规划。
