# LiveCorrect · 动态正确优先

**每轮估计正确完成的机会，再发放一片预算。** LiveCorrect 从同一份生成模型读取当前前缀的 Hidden State，预测自然 EOS、答案合规和数值正确的条件概率。多选背包在整批请求间规划未来跨度，默认每轮最多给 8 道题各发 16 Token。

[方法目录](README.md) · [分配算法](#3-预算分配算法) · [预测器](#4-predictor-设计) · [训练](#5-predictor-训练) · [手算与复现](#6-完整计算示例) · [运行命令](#7-代码结构与使用方法)

## 1. 方法概述

### 1.1 设计动机

甲题很快就会写完，但算式可能有误。乙题还要多算几步，最后给出合规正确答案的机会更大。如果两题共享 32 个 Token，先让谁继续？第 6 节演示为什么正确性预测可以改变优先顺序，以及一次规划如何在下一轮被修正。

### 1.2 核心思想

每个可行请求有一条曲线，表示从当前前缀再给不同长度时自然结束且直接答对的概率。算法选择使整批概率之和最大的跨度组合。先执行其中一片，等待本轮授权全部结算，按新前缀和真实余额重新求解。早停、等待和补答仍由现有运行协议处理。

### 1.3 方法属性

| 属性 | LiveCorrect |
|---|---|
| 标识与入口 | `live_correct` · `LiveCorrectPolicy` · `reasoning_policy_factory` |
| 在线输入 | 当前前缀末位向量、已提交长度、预算快照、硬上限、批内注册顺序 |
| 预测目标 | 在追加跨度内自然 EOS，且自然输出通过答案契约并被评分器判对 |
| 预算分配 | 同步轮次、滚动多选背包、最多 K 条授权 |
| 预测头 | 本方法独立训练，默认 1,536 → 128 → 33 |
| 正式配置 | GSM8K、Qwen2.5-1.5B-Instruct、W=16、Q=16、K=8、单题上限 256 |
| 验证状态 | 需独立训练并检查发布清单 |

### 1.4 方法来源


[LiveFinish](live_finish.md) 估计自然完成概率，与本方法共用滚动求解流程。两者读取同一份原始轨迹，各自准备特征、训练并加载预测头。[LiveGain](live_gain.md) 的价值定义还考虑立即作答和补答。本方法只在最终评估时统计补答。

## 2. 问题定义与优化目标

### 2.1 符号定义

| 符号 | 含义 |
|---|---|
| $P_i$ | 模板渲染后实际输入的有效 Token 数 |
| $a_i,C_i$ | 已提交的推理 Token 数与单题硬上限 |
| $s_{i,a}$ | 输入及已经生成的前 $a$ 个 Token 所确定的状态 |
| $R_i$ | 从当前状态到首次自然 EOS 的剩余长度，含 EOS |
| $V_i,Y_i$ | 自然答案合规、合规后的数值被判对 |
| $W,Q,K$ | 预测窗口、每次授权上限、每轮最多授权的请求数 |
| $U,h_i$ | 池内未分配余额、给第 $i$ 题规划的追加跨度 |

### 2.2 优化目标

$$
F^+_{i,a}(h)=P(R_i\le h,\ V_i=1,\ Y_i=1\mid s_{i,a}),\qquad F^+_{i,a}(0)=0.
$$

对每轮候选集，求解

$$
\max_{h_i\in H_i} \sum_i F^+_{i,a_i}(h_i)
\quad\text{满足}\quad \sum_i h_i\le U.
$$

概率之和是当前计划对应的期望自然正确题数。期望可加，无需假定请求彼此独立。重新规划会改变未来执行路径，当前快照的最优解无法保证跨轮全局最优。

### 2.3 预算约束

$$
H_i=\{jW\mid j=0,1,\ldots,\lfloor\min(U,C_i-a_i)/W\rfloor\}.
$$

每题保留零选项。超出可行范围的输出直接裁掉，保留原始概率。$Q$ 是 $W$ 的正整数倍，实际可发额度取决于计划和余额。$K$ 只限制本轮发放数，32 题仍需要全部注册并为其预留驻留容量。补答使用独立的额度池。

## 3. 预算分配算法

### 3.1 决策输入与候选筛选

有请求尚持有余额或在途许可时等待。轮次结束后选择开放、未被 Hold、没有在途或剩余额度且尚未达到硬上限的请求。只有至少还能分到一个完整窗口的请求需要预测。

会话按 `FeatureRequest(query_id, expected_consumed)` 缓存数值结果。首次观测可行请求，后续只请求缓存缺失的行。核对行序、实际位置、网格、有限性和单调性。等待期间其他题可能消耗或归还额度，因此每轮重新裁剪缓存曲线。

### 3.2 如何计算规划和优先级

以已考虑的前 $i$ 道题、恰好花费 $b$ 个 Token 为状态，令 $D_0(0)=0$，其余不可达。

$$
D_i(b)=\max_{h\in H_i,\ h\le b}
\left[D_{i-1}(b-h)+F^+_{i,a_i}(h)\right].
$$

较长且没有提高价值的选项可以删除。最终从 $b\le U$ 中选最大值，平分优先总成本更低者。总成本也相同时，优先给注册顺序靠前的题更长跨度。回溯得到整批规划 $h_i^*$。

### 3.3 排序与授权

只对正跨度请求排序，主键为 $F^+_{i,a_i}(h_i^*)$ 降序，再按跨度升序、批内顺序裁决。取前 $K$ 题，依次授权

$$
g_i=\min(Q,h_i^*,C_i-a_i,U_{\rm remaining}).
$$

这里用整段的累计概率排序。背包已经把追加成本计入总预算约束。计划中的未来 Token 没有提前扣账。各题最多执行当前一片，其余请求等待。自然 EOS 时未用授权回池。

### 3.4 算法伪代码

```text
等待本轮所有授权耗尽或归还
读取同一快照的候选、未分配余额和单题余量
对能再推理一窗且前缀已变化的请求，批量读取 Hidden State
使用独立的 LiveCorrect 预测头计算 q、v、c 和完整 F⁺
按当前余额裁剪所有曲线并加入 (0, 0)
动态规划求出每道题的追加跨度
按整段正确完成概率、跨度、注册顺序选取前 K 个正跨度请求
若有可发放项，原子提交每题最多 Q 个 Token
否则按停止原因结束剩余可决策请求
发生冲突时重新取快照，复用仍匹配的前缀预测
```

### 3.5 边界情况

| 场景 | 处理 |
|---|---|
| 有其他题正获授权，本题跨度为 0 | 等待下一轮，仍可重新入选 |
| 所有可行曲线均无正值 | `Finish(Reason.POLICY)`，记录 `no_positive_gain` |
| 剩余余额或所有单题余量不足一窗 | 记录 `below_grid`，不外推不足一窗的收益 |
| 整池耗尽 | 沿用 Runner 的预算终止路径 |
| 预测缺失、位置错位、网格错误 | 失败并清理。禁止使用上一位置向量填补 |
| 规划冲突 | 未生效的授权不计入账本。按新快照重算 |
| 已有合规答案但因预算截断未 EOS | Workflow 可以直接采用。该结果不计入自然 EOS 且正确 |
| 缺少合规答案 | 正式配置允许策略停止后补答一次，每题上限 16，补答不参与 Predictor 标签 |

### 3.6 计算复杂度与额外开销

令 $N$ 为候选数，$M=C/W$，$B=\lfloor U/W\rfloor$。每轮最多检查 $O(NBM)$ 次背包转移，当前求解器保存跨度元组以稳定裁决，单次元组操作最多额外花费 $O(N)$。排序 $O(N\log N)$，预测结果缓存 $O(NM)$。观察调用、预测和求解耗时已包含在推理墙钟中。减少重复预测行不能直接推导出等比例的端到端提速。

## 4. Predictor 设计

### 4.1 预测目标

从当前前缀向前看，令第 $k$ 个区间为 $I_k=((k-1)W,kW]$。同一份当前向量一次产生以下三个量。

| 输出 | 条件含义 | 数量 |
|---|---|---:|
| $q_k$ | 进入该窗时仍在推理，在本窗发生首次 EOS 的概率 | 16 |
| $v_k$ | 给定本窗 EOS，自然答案符合契约的概率 | 16 |
| $c(s_a)$ | 给定在观测范围内自然 EOS 且答案合规，数值正确的概率 | 1 |

同一前缀下所有未来窗口共用 $c(s_a)$，新前缀重新预测。该近似减少稀疏的正确性监督在不同输出间的分散，也会忽略条件正确率随未来结束时间变化的差异。当前只实现 33 维方案。

### 4.2 输入特征

使用 `post_norm_last_valid_bf16_v1`，取最后一层最终 RMSNorm 后、词表投影前的 1,536 维 BF16 向量。位置从零开始。

| 已提交长度 | 读取位置 | 含义 |
|---:|---|---|
| 0 | $P-1$ | 首轮零授权 Prefill 后，可用于生成第 1 个 Token |
| 16 | $P+15$ | 已读入第 16 个输出，可用于生成第 17 个 |
| $a$ | $P+a-1$ | 当前完整已提交前缀末位 |

产生第 16 个 Token 的那次采样仅处理到第 15 个 Token。由[单模型后端](../architecture/single-model-hidden-state.md)在观测时补齐已提交的末位，保留 KV 与待采样状态。观测不扣输出预算。策略只持有数值预测，生成后端负责基础模型，线上不开启 `track_prefixes`，不创建独立编码器。

### 4.3 网络结构

```text
当前隐藏状态 [B, 1536]，BF16 转 CPU FP32
  → Linear(1536, 128) → GELU → Dropout(0.1)
  → Linear(128, 33)
  → 前 16 个为 EOS logits，中间 16 个为合规 logits，末 1 个为正确率 logit
  → 分别取 Sigmoid，组合为累计概率曲线
```

默认共有 200,993 个可训练参数，基础模型冻结，推断和选模时关闭 Dropout。网络不接收参考答案、池内余额、当前平均预算或其他策略的预测结果。

### 4.4 输出定义

令 $S_0=1$，$S_k=S_{k-1}(1-q_k)$。在请求进入下一窗之前，任何 EOS 都会终止推理，包括格式无效和数值错误。于是

$$
F^{\rm EOS}_a(mW)=1-S_m,\qquad
F^{\rm valid}_a(mW)=\sum_{k=1}^{m}S_{k-1}q_kv_k,
$$

$$
\boxed{F^+_a(mW)=c(s_a)F^{\rm valid}_a(mW)}.
$$

满足 $0\le F^+\le F^{\rm valid}\le F^{\rm EOS}\le 1$。当前前缀已包含存活至 $a$ 的信息，无需再次除以起点存活率。

### 4.5 与 Policy 的交互

`predict(values)` 接收按观测行序排列的 BF16 矩阵，返回各行的完整累计曲线及条件概率。Decision 或 Trace 中的 `curves` 保存可预测请求的曲线，`components` 只记录本轮重新计算行的 `q/v/c`。用 `updated`、`positions` 和 `expected_consumed` 对齐请求。`planned` 表示未来跨度，`grants` 为本轮实际发放。逐题动态 `allocation` 保持为空。

## 5. Predictor 训练

### 5.1 数据划分

GSM8K 使用与其他方法一致的问题划分。训练 6,000 题，验证 700 题，按验证 ID 排序后前 400 题选模、后 300 题独立回放。同题所有轨迹和前缀只属于一个分区。每题独立采样 20 条，总计 134,000 条。回放题不参与拟合、早停和选模。

### 5.2 轨迹采集与特征

[公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)控制库容量和根种子。[训练入口](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_correct/train.json)的 `trajectory_version` 默认选择 `raw-v1`，`version` 默认发布 `study-1`。本方法通过 `data.draws_per_question` 和 `data.hard_cap` 选取每题前 20 条、每条最多 256 Token。已有相同原始库时跳过采集，直接执行训练。`--prepare-only` 只准备本方法的数据。详见[共享轨迹使用指南](../guides/shared-trajectories.md)。

公共采集根种子 1301，温度 0.7、top-p 0.95，自然 EOS，单条最多 256 Token。用保存的 Token IDs 解码自然输出。只对 EOS 样本调用 [Answer Contract](../../src/vbl_tasks/contracts/numeric.py)，仅对合规答案调用[数值评分器](../../src/vbl_evaluation/scorers.py)。合规性、条件正确性及解析状态按题目和采样种子对齐，存入 LiveCorrect 自己的 `derived` 目录。整个准备过程不发起补答。

离线 Transformers 因果前向沿每条路径提取 $a=0,16,\ldots,240$ 且严格小于轨迹长度的位置。终态不作为下一轮样本。每条轨迹最多 16 个前缀。同题起点的 20 次后续结果分别参与损失。BF16 特征缓存按方法、来源版本和分区隔离，加载前校验摘要及尺寸。

### 5.3 标签与掩码

| 事件 | EOS 标签 | 合规标签 | 条件正确标签 |
|---|---:|---:|---:|
| 进入窗口且仍未结束 | 0 | 屏蔽 | 屏蔽 |
| 本窗 EOS，答案不合规 | 1 | 0 | 屏蔽 |
| 本窗 EOS，合规但错误 | 1 | 1 | 0 |
| 本窗 EOS，合规且正确 | 1 | 1 | 1 |
| EOS 后的窗口或超出观测范围 | 屏蔽 | 屏蔽 | 屏蔽 |

例如从已生成 192 Token 的状态开始，第 228 个 Token 合规正确地 EOS。未来 EOS 监督为 `[0,0,1,屏蔽]`，仅第 3 窗监督合规，正确率输出监督一次。到 256 仍未 EOS 时为 `[0,0,0,0]`，正确性未知。恰在 256 EOS 时最后一窗为 1。参考答案无效或执行失败会中止采集。

### 5.4 损失函数

每个前缀的 $A$ 为风险窗口集合，$e_k$ 为本窗 EOS 指示，$k^*$ 仅在观察到 EOS 时存在。

$$
\mathcal L =
\sum_{k\in A}\mathrm{BCE}(q_k,e_k)
+\mathbf 1_{\rm EOS}\mathrm{BCE}(v_{k^*},V)
+\mathbf 1_{\rm EOS\land V}\mathrm{BCE}(c,Y).
$$

实现直接在有效 logits 上计算二元交叉熵。三项系数为 1，先按前缀求和，再对批内前缀平均。无合规样本的批次不产生正确率梯度。长轨迹贡献较多前缀，应按独立题数和轨迹数判断证据强度。

### 5.5 训练超参数

| 参数 | 默认值 |
|---|---|
| 优化器 | AdamW，学习率 `3e-4`，权重衰减 `0.01` |
| 训练批大小 | 1,024 个前缀，按前缀打乱 |
| 训练轮次 | 最多 20 轮，连续 3 轮无改善停止 |
| 初始化种子 | 0、1、2，共用本方法的训练轨迹 |
| 训练精度 | 预测头 FP32，特征缓存 BF16 |

### 5.6 验证与选模

对每个选模前缀，在 $h\le256-a$ 的所有完整端点计算累计正确完成预测与真实事件指示的平方差。先对该前缀的端点平均，再对前缀平均。合规正确 EOS 后的可见累计端点标签为 1。选择该 Brier 分数最低的轮次和种子，持平时取联合负对数似然更低者。

`selection.json` 包含候选、入选轮次、监督数量、分长度与跨度的校准、按已生成长度统计的经验对照、固定条件正确率对照。`calibration.cumulative` 汇总所有可见端点，每个端点等权，与选模分数的前缀等权口径不同。分类只有一个类别时，AUROC 与平均精度记为 `null`。独立回放比较只用 EOS、加入合规、再加入条件正确率三种曲线。

## 6. 完整计算示例

### 6.1 两道题如何竞争预算

设 $U=32,W=Q=16$，两题均至少还可生成 32 Token。下表为构造的预测值。

| 题目 | $q_1,q_2$ | $v_1,v_2$ | $c$ | $F^+(16)$ | $F^+(32)$ |
|---|---|---|---:|---:|---:|
| A | 0.8，0.5 | 0.8，0.5 | 0.1 | 0.064 | 0.069 |
| B | 0.4，0.5 | 0.8，0.5 | 0.9 | 0.288 | 0.423 |

以 B 为例，第一窗贡献 $0.4\times0.8\times0.9=0.288$。第二窗开始前尚未 EOS 的概率为 0.6，新增 $0.6\times0.5\times0.5\times0.9=0.135$。总和为 0.423。

在三种用满预算的规划中，A 独占 32 的价值为 0.069，均分为 0.352，B 独占 32 为 0.423。背包选 B 规划 32，本轮只发 16。A 在第一窗更可能 EOS，B 的自然正确完成机会更大。

### 6.2 重新预测、等待与回收

假设 B 用满 16 后仍未完成，新状态的下一窗正确完成概率下降至 0.04。此时 A 的缓存值仍为 0.064，余下 16 将改发给 A。若 A 在 10 Token 后自然 EOS，回池 6，剩余不足一窗。停止推理后由 Workflow 判断是否还需补答。

### 6.3 用项目求解器复算

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from vbl_policies.common.optimization import knapsack
print(knapsack({"A": {0: 0, 16: .064, 32: .069}, "B": {0: 0, 16: .288, 32: .423}}, 32))
print(knapsack({"A": {0: 0, 16: .064}, "B": {0: 0, 16: .04}}, 16))
PY
```

两次规划分别为 `A=0, B=32` 和 `A=16, B=0`。

## 7. 代码结构与使用方法

### 7.1 代码职责

| 入口 | 职责 |
|---|---|
| [工厂](../../src/vbl_policies/live_correct/factory.py)、[协议](../../src/vbl_policies/live_correct/protocol.py) | 校验模型、任务、自然评分规则和覆盖范围 |
| [策略](../../src/vbl_policies/live_correct/policy.py)、[滚动调度](../../src/vbl_policies/common/rolling.py)、[背包](../../src/vbl_policies/common/optimization.py) | 组装方法默认值、申请观测、缓存数值结果、规划及授权 |
| [网络](../../src/vbl_policies/live_correct/predictor/model.py)、[推断](../../src/vbl_policies/live_correct/predictor/inference.py) | 组合三类条件概率，加载私有权重 |
| [私有准备](../../src/vbl_policies/live_correct/training/__init__.py)、[标签](../../src/vbl_policies/live_correct/training/labels.py)、[训练器](../../src/vbl_policies/live_correct/training/trainer.py) | 读取轨迹、构造监督、拟合、选模、报告校准 |
| [离线回放](../../tools/policies/live_correct/replay.py) | 可选分析，仅使用预留题 |
| [测试](../../tests/policies/test_live_correct.py) | 掩码、概率、选模、兼容性及调度验证 |

### 7.2 配置入口

[策略参数](../../configs/policies/live_correct.json) · [训练配置](../../configs/predictors/live_correct/qwen2.5-1.5b-instruct.json) · [实验目录](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_correct/) · [公共设置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/base.json) · [推理和补答](../../configs/workflows/reasoning.json)

### 7.3 运行与接入

按[后端指南](../guides/backend.md#5-在同一请求上读取隐藏状态)准备补丁版 vLLM V1、GPU、模型和数据。在项目根目录执行。

```bash
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
lc="$x/live_correct"
```

#### 小规模复现

以下命令只跑 LiveCorrect。轨迹、特征、权重和运行归档均在新建的临时目录中。

```bash
trial=$(mktemp -d /tmp/vbl-live-correct-XXXXXXXX) || exit 1
root="$trial/artifacts"
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl \
  --version trial --smoke 24 14 --artifact-root "$root"
"$py" scripts/train.py --config "$lc/train.json" --source-version trial \
  --version checked --artifact-root "$root"
"$py" - "$lc/run.json" "$trial/run.json" <<'PY'
import json, sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
cfg = json.loads(source.read_text())
cfg["base"] = str((source.parent / cfg["base"]).resolve())
cfg["methods"] = [dict(policy="live_correct", predictor_version="checked")]
target.write_text(json.dumps(cfg))
PY
"$py" scripts/run.py --config "$trial/run.json" --artifact-root "$root" \
  --limit 16 --record-level trace --output "$trial/run"
```

可选回放在单独进程中以冻结模型离线提取预留题特征。沿用同一终端的变量。核对并汇报后清理本次临时目录。

```bash
key=gsm8k/qwen2.5-1.5b-instruct/live_correct
"$py" -m tools.policies.live_correct.replay \
  --model models/llm/Qwen2.5-1.5B-Instruct \
  --predictor "$root/predictors/$key/checked" --source "$root/trajectories/gsm8k/qwen2.5-1.5b-instruct/trial" \
  --rates 128 192 --capacity 8 --quantum 16 --output "$trial/replay.json"
```

#### 从头采集与训练

正式版本默认为 `study-1`。初次训练需未占用的版本目录。已有权重只做运行时可跳过采集和训练。默认实验还包含 RoundRobin 和 Fixed 两项对照。

```bash
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl
"$py" scripts/train.py --config "$lc/train.json"
"$py" scripts/run.py --config "$lc/run.json" --formal --check
"$py" scripts/run.py --config "$lc/run.json" --formal --record-level decision \
  --output results/experiments/live-correct-full
```

#### Python 接入

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

model = Path("models/llm/Qwen2.5-1.5B-Instruct")
root = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/live_correct")
factory = build_factory(
    "live_correct", checkpoint=root / "study-1/predictor.json",
    model_sha256=fingerprint(model_files(model)), quantum=16, capacity=8,
)
```

将 `factory` 作为 `reasoning_policy_factory` 传入 `ReasoningWorkflow`。直接接入时调用方保证真实模型、模板、采样和评分协议匹配。实验入口会自动核对。`cache_predictions=False` 用于诊断复验。

### 7.4 权重兼容性

`predictor.json` 使用 `model.schema="natural_correct_v1"`，另需对应 `head.safetensors`。校验所有者、特征协议、模型文件摘要、网格和权重 SHA-256。旧统计权重和其他方法权重不会加载。推理上限可在训练覆盖内缩小，平均预算 128、192 复用同一套权重。改变生成协议、模型、答案契约或评分规则后需要匹配的新权重。补答额度不参与自然正确标签。

## 8. 实验验证与局限性

### 8.1 验证方法

先运行本方法的单元测试，再用独立开发集检查边界和预算守恒。

### 8.2 结果记录

按[实验指南](../guides/experiments.md)使用本次新生成的完整矩阵，分别报告准确率、直接正确、补答和实耗。

### 8.3 适用条件与局限

- 较小 K 可以集中发放额度，也可能降低并行度或延迟部分请求。应在相同 K、Q 和问题划分下与 LiveFinish 对照。
- 截断时已经出现合规答案、自然 EOS 后仍需补答，都会使自然正确率和最终准确率产生差异。正式实验需要同时报告两者。
- 离线 Transformers 与在线 vLLM 的 BF16 结果可能略有差异。接近的规划价值可能交换顺序。
