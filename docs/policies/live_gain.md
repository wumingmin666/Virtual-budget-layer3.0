# LiveGain · 动态增益

**每轮比较继续推理和现在作答的最终正确率。** LiveGain 从生成后端读取当前前缀的 Hidden State，预测包含立即停止在内的 17 个端点正确率。滚动背包在整批请求中选择净收益最高的跨度组合，每轮最多给 8 题各发 16 Token。

[方法目录](README.md) · [分配算法](#3-预算分配算法) · [预测器](#4-predictor-设计) · [训练](#5-predictor-训练) · [手算与复现](#6-完整计算示例) · [运行命令](#7-代码结构与使用方法)

## 1. 方法概述

### 1.1 设计动机

甲题现在作答估计有 85% 的机会答对，再算 32 Token 可提高到 88%。乙题从 30% 提高到 65%。如果只能让一题继续 32 Token，甲的最终正确率更高，乙能多获得 35 个百分点的正确率，LiveGain 会选乙。

### 1.2 核心思想

把当前前缀按统一 Workflow 作答的正确率当作基准。对每个追加跨度计算相对基准的净收益，允许短期下降、远期上升。每轮先规划完整跨度，只执行第一片。下一轮依据已提交的真实前缀和剩余预算修正计划。

### 1.3 方法属性

| 属性 | LiveGain |
|---|---|
| 正式标识与调度类 | `live_gain` · `LiveGainPolicy` |
| 优化目标 | 在共享推理预算内提高最终答对题数的期望，计入直接作答和补答 |
| 预测时机 | 初始 Prefill 后和各轮新增的开放前缀末位 |
| 输入与输出 | 当前 1,536 维 Hidden State → 17 个相对预算端点的最终正确率 |
| 分配方式 | 滚动多选背包、允许零推理、提前 EOS 回收、无正收益可停推 |
| 运行时可见信息 | 模型观测、已提交长度、硬上限、池余额、注册顺序。无参考答案或在线试答 |
| 正式配置 | GSM8K、Qwen2.5-1.5B-Instruct、W=16、Q=16、K=8、单题上限 256 |

### 1.4 方法来源

LiveGain 是 v03 的研究方法。与 [GreedyGain](greedy_gain.md) 一样，监督信号来自不同推理长度下的最终评分。GreedyGain 在首轮预测一次，每题先给一个窗口，按单位 Token 净收益追加。LiveGain 可以从零预算直接停止，并在推理过程中更新预测。[LiveCorrect](live_correct.md) 关注自然 EOS 且合规正确，LiveGain 还考虑截断时已经出现的合法答案和后续补答。

三种在线策略使用同一套单模型观测与轮次控制接口，共享原始轨迹，各自准备数据、训练、选择和加载预测头。旧 Token 统计实现已移除，仅作为历史记录。

## 2. 问题定义与优化目标

### 2.1 符号定义

| 记号 | 含义 |
|---|---|
| $P_i$ | 提交给模型的有效输入 Token 数，含模板 |
| $a_i,C_i$ | 第 $i$ 题已提交推理长度、单题硬上限 |
| $s_{i,a},z_{i,a}$ | 输入与已生成前缀定义的状态、该状态末位的 Hidden State |
| $U,h_i$ | 当前未分配推理额度、计划从此刻追加的最大长度 |
| $W,Q,K$ | 预测间隔、单次实际授权上限、每轮最多授权题数 |
| $Y_a(h)$ | 从当前状态最多再推理 $h$ 个 Token 后，按正式流程作答的二元评分 |
| $V_a(h)$ | 给定当前状态时 $Y_a(h)=1$ 的概率 |

### 2.2 优化目标

对任意状态，$V_a(0)$ 表示现在结束推理并按同一流程作答的正确率。追加 $h$ 的价值为

$$
G_a(h)=V_a(h)-V_a(0)
=P(Y_a(0)=0,Y_a(h)=1\mid s_a)-P(Y_a(0)=1,Y_a(h)=0\mid s_a).
$$

公式中的两项分别表示错转对、对转错的概率。$G_a(0)=0$，其他收益位于 $[-1,1]$。增加推理可能改变补答结果，也可能产生错误但格式合规的直接答案。

$$
\max_{h_i\in H_i}\sum_i \widehat G_{i,a_i}(h_i)
\quad\text{满足}\quad \sum_i h_i\le U.
$$

每道题的停止基准在当前快照内固定，因此这个目标等价于最大化当前计划下的预期最终正确题数。期望求和无需假设题目独立。下一轮会改变执行路径，单次最优计划无法保证跨轮全局最优。

### 2.3 预算约束

$$
H_i=\{jW\mid 0\le j\le\lfloor\min(U,C_i-a_i)/W\rfloor,\ j\in\mathbb Z\}.
$$

所有题都有零选项。规划用完整跨度作为成本，实际按已生成 Token 记账。补答池独立，每题最多 16 Token。修改补答规则会改变收益标签。

#### 预测窗口与调度时间片

$W$ 由权重决定，$Q$ 取 $W$ 的正整数倍。$K$ 只限制一轮新发授权数量。即便 $K=8$，32 题批次仍需允许 32 个请求驻留。调整 K、Q 或平均预算无需重新训练。

## 3. 预算分配算法

### 3.1 决策输入与候选筛选

等上一轮的所有授权消耗或归还，且没有在途许可。候选为开放、未被 Hold、没有剩余额度或在途许可、尚未达硬上限的请求。只有还能获得一个完整窗口的候选需要观测。

会话以 `FeatureRequest(query_id, expected_consumed)` 为键缓存完整预测。前缀没有变化的请求保留原预测，每轮按最新余额重新裁剪。即使本轮计划为零，后续仍可重新入选。

### 3.2 从预测分布计算优先级

#### 第一步　从端点正确率计算净收益

预测头给出 $\hat p_0,\ldots,\hat p_{16}$。策略检查长度、有限性和概率范围，再计算 $\hat G(jW)=\hat p_j-\hat p_0$。保留每个可行端点和 $(0,0)$。不做单调化、累计求和或截负。

#### 第二步　求整批的跨度组合

用 $D_i(b)$ 表示前 $i$ 题恰好规划 $b$ 个 Token 时的最大收益。初始化 $D_0(0)=0$，其余不可达。

$$
D_i(b)=\max_{h\in H_i,\ h\le b}
[D_{i-1}(b-h)+\hat G_{i,a_i}(h)].
$$

若较短跨度的价值已经不低于某个较长跨度，可以删去这个较长选项。求解器仍会检查更远的端点，所以首窗为负也可以规划到第 2、3 窗或更远。最终在 $b\le U$ 中选最大值，平分优先总成本更小者，仍相同则让注册靠前的题优先获得较长跨度。

#### 第三步　从规划得到执行优先级

对规划跨度 $h_i^*>0$ 的请求计算

$$
\mathrm{Priority}_i=\hat G_{i,a_i}(h_i^*).
$$

这里使用完整规划的净收益。追加长度已经作为背包成本进入约束，再除以长度会另行偏好短计划。

### 3.3 排序与授权

按优先级降序、规划跨度升序、注册顺序选取前 $K$ 题，依次授权

$$
g_i=\min(Q,h_i^*,C_i-a_i,U_{\mathrm{remaining}}).
$$

仅当前片进入账本。计划中其余 Token 没有预留，下一轮可改选其他请求。自然 EOS 时未消耗额度归还推理池。

### 3.4 算法伪代码

```text
等待上一轮所有授权结算
读取候选、当前余额与单题余量
按本批前缀缓存找出缺少预测的请求
向生成后端申请这些末位向量，检查行序与位置
用 LiveGain 头批量预测 17 个端点，减去当前停止基准
对所有请求重新裁剪可行跨度，加入零选项
多选背包求整批追加计划，按完整净收益选择前 K 题
有计划时原子提交每题最多 Q 个 Token
没有可发放项时区分非正收益与不足一窗，结束剩余可决策请求
若计划冲突则读取新快照，复用仍匹配的预测
```

### 3.5 边界情况

| 场景 | 行为 |
|---|---|
| 第一窗为负，远期为正 | 保留远期正收益选项，若入选则先执行当前一片 |
| 其他题获授权，本题为 0 | 等待，保留前缀状态 |
| 有可行窗口，但都没有正收益 | `no_positive_gain`，提交 `Finish(Reason.POLICY)` |
| 余额或各题余量不足一窗 | `below_grid`，不外推不足一窗的收益 |
| 推理池耗尽 | 走 Runner 的正常预算终止路径 |
| 已有合规答案 | 即使未 EOS，也直接采用。错误的合法答案不会重试 |
| 无合规答案 | 正式配置允许策略停止后补答一次，包括零推理题 |
| 观测错位、输出越界或非有限值 | 报错并清理本批，不用上一位置的向量填补 |

### 3.6 计算复杂度与额外开销

令候选数为 $N$，窗口数 $M=256/W$，预算网格数 $B=\lfloor U/W\rfloor$。每轮最多检查 $O(NBM)$ 个背包转移，当前求解器为稳定裁决存储跨度元组，单次元组操作额外花费至多 $O(N)$。排序为 $O(N\log N)$，预测缓存为 $O(NM)$。减少预测行数不代表端到端耗时等比例下降，初始 Prefill、末位补算、背包和补答都需要实际测量。

## 4. Predictor 设计

### 4.1 预测目标

给定当前前缀 $s_a$，估计在不同的**追加**额度下按完整 Workflow 得到正确答案的概率。若已推理 96 Token，则输出索引 2 表示最多再给 32 Token，即总长度达到 128 时的作答结果。线上没有真实的立即作答分支，$p_0$ 同样由网络预测。

### 4.2 输入特征

使用 `post_norm_last_valid_bf16_v1`，取最后一层最终归一化后、词表投影前的 1,536 维 BF16 向量。

| 已提交推理长度 | 零基位置 | 含义 |
|---:|---:|---|
| 0 | $P-1$ | 零授权 Prefill 后，可用于生成第 1 个 Token |
| 16 | $P+15$ | 已读入第 16 个输出，可用于生成第 17 个 |
| $a$ | $P+a-1$ | 当前完整前缀末位 |

产生第 16 个 Token 的那次采样只处理到第 15 个 Token。[单模型后端](../architecture/single-model-hidden-state.md)在观测时补齐已提交末位，保留 KV 与待采样状态。观测不消耗输出预算。线上只加载一份生成模型，策略不启用 `track_prefixes`，不启动另一个编码器。

### 4.3 网络结构

```text
当前末位 Hidden State [B, 1536]，BF16 转 CPU FP32
  → Linear(1536, 128) → GELU → Dropout(0.1)
  → Linear(128, 17) → Sigmoid
  → 立即作答正确率和 16 个未来端点正确率
```

默认共 198,929 个可训练参数。冻结基础模型，选模和在线推断关闭 Dropout。网络不输入参考答案、预算余额、当前平均预算、其他请求信息或额外 Token 统计量。

### 4.4 输出定义

| 输出 | 监督含义 |
|---|---|
| $\hat p_0$ | 现在结束推理并按契约作答的正确率 |
| $\hat p_1$ | 再推理最多 16 Token 后的最终正确率 |
| $\hat p_j$ | 最多追加 $16j$ Token 后的最终正确率 |
| $\hat p_{16}$ | 从初始状态最多推理 256 Token 后的正确率。其他状态屏蔽该维 |

各端点独立使用 Sigmoid，概率之和无约束。若 $a=96$，训练最多监督到 $j=10$，运行再依据单题上限和余额截短。

### 4.5 与 Policy 的交互

预测头批量返回概率。`LiveGainPolicy.value_row` 将其转换成 16 个有符号的净收益。决策归档中的 `components[query_id].probabilities` 保存更新行的 17 个端点，`curves` 保存候选的完整收益曲线，`limits` 确定有效范围。通过 `positions`、`updated`、`planned`、`selected` 和 `grants` 可以复算每轮的预测和授权。

## 5. Predictor 训练

### 5.1 数据划分

| GSM8K 分区 | 题数 | 每题采样 | 轨迹数 |
|---|---:|---:|---:|
| 训练 | 6,000 | 20 | 120,000 |
| 选模 | 400 | 20 | 8,000 |
| 独立回放 | 300 | 20 | 6,000 |
| 正式测试 | 1,319 | 不参与训练 | — |

上表为正式配置。验证题按 ID 排序，前 4/7 用于选模，其余留给独立回放。同一道题的不同轨迹和前缀始终在同一分区。LiveGain 与其他学习方法共享原始轨迹，独立准备补答、评分、前缀特征和训练标签。

### 5.2 读取轨迹与准备端点评分

[公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)控制库容量和根种子。[训练入口](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_gain/train.json)的 `trajectory_version` 默认选择 `raw-v1`，`version` 默认发布 `study-1`。本方法通过 `data.draws_per_question` 和 `data.hard_cap` 选取每题前 20 条、每条最多 256 Token。已有相同原始库时跳过采集，直接执行训练。`--prepare-only` 只准备本方法的数据。详见[共享轨迹使用指南](../guides/shared-trajectories.md)。

`derived` 中的[端点补答和评分](../../src/vbl_policies/common/answer_data.py)按方法隔离。仅改变评分规则时可复用补答。两个 Gain 方法使用相同的基础轨迹和补答配置，仍会分别运行补答，结果可能有差异。`probe_cost` 记录构建当前端点所需的实际成本。

公共采集只生成基础轨迹，根种子 1301，温度 0.7、top-p 0.95，允许自然 EOS，硬上限 256。以下步骤在本方法的私有准备阶段执行，补答采用[正式工作流](../../configs/workflows/reasoning.json)。

1. 从公共库选择实际输入 IDs、推理 IDs、种子、长度和 EOS 标记。
2. 每 16 Token 从原始 IDs 截取前缀，含空前缀。按 `numeric_boxed@1` 解析，已有合规答案时直接评分。
3. 没有合规答案时执行一次约束补答，温度 0、top-p 1、种子 0，每题独立保证最多 16 Token。补答仍无效计错。引擎异常或无效参考答案中止准备。
4. 用 NumericScorer 记录 `success`，同时保存 `sources`、`answer_tokens` 和实际补答次数 `requests`。同题零预算贪心补答只生成一次，EOS 后复用首次覆盖终点的评分和逻辑成本。
5. 补答结束后单独使用冻结模型对原始轨迹做因果前向，按 $P+a-1$ 提取所有开放前缀。BF16 缓存按来源、模型、分区、特征协议和网格校验。只提取训练与选模分区，独立回放另行执行。

正式配置有 134,000 条轨迹、2,278,000 个逻辑评分端点。实际补答请求会因直接作答和复用而减少。每条轨迹最多 16 个开放前缀，全部原始向量的存储上限约 6.13 GiB，另需保存轨迹和训练产物。

### 5.3 从轨迹构造配对标签

设一条推理轨迹实际生成 $n$ 个 Token，绝对端点评分为 $Y[0],\ldots,Y[16]$。只在 $a=kW<n$ 时创建状态。其相对标签为

$$
y_j=Y[k+j],\qquad 0\le j\le 16-k,\qquad D_j=y_j-y_0.
$$

例如某条轨迹在绝对长度 0、16、32、48、64、80 时的评分分别为 0、0、0、1、1、0。在 32 Token 状态，立即评分为 0，追加 16、32、48 的收益标签依次为 $+1,+1,0$。在 48 Token 状态，立即评分变为 1，追加 16、32 的标签变为 $0,-1$。

若在第 73 个 Token 自然 EOS，最后一个开放状态在 64。80 及以后的可达端点沿用终止评分。若到 256 仍未 EOS，256 的正式作答结果也是已知标签。只有超出总覆盖范围的列填入 `-1` 并屏蔽，收益标签中的 $-1$ 仍是有效的对转错事件。

每条轨迹保留自己的配对标签。相同初始输入的 20 条记录贡献未来结果的经验分布，共用的贪心零预算答案只有一次观测。推理开始后，即使已生成长度相同，前缀内容也会不同。每题 20 次采样不代表每个中间状态都有 20 条独立续写。

### 5.4 损失函数

设当前前缀有 $m$ 个有效未来窗口。用 logits 计算二元交叉熵，停止基准和全部未来端点各占一半。

$$
L_{\rm prob}=\tfrac12\operatorname{BCE}(\hat p_0,y_0)
+\frac{1}{2m}\sum_{j=1}^m\operatorname{BCE}(\hat p_j,y_j).
$$

令 $e_j=(\hat p_j-\hat p_0)-(y_j-y_0)$。同时监督首窗与跨窗净收益。

$$
L_{\rm gain}=
\begin{cases}
e_1^2,&m=1,\\
\tfrac12e_1^2+\dfrac{1}{2(m-1)}\sum_{j=2}^m e_j^2,&m>1.
\end{cases}
\qquad L=L_{\rm prob}+\lambda L_{\rm gain}.
$$

先按每个前缀的有效窗口归一化，再按前缀等权取平均。这样能限制早期状态因可行窗口多而获得的额外权重。长轨迹仍然提供更多前缀。配对监督改变误差权重，与正确率监督使用同一批观测。

### 5.5 训练超参数

| 参数 | 默认值 |
|---|---|
| 优化器 | AdamW，学习率 0.0003，权重衰减 0.01 |
| Batch Size | 1,024 个开放前缀 |
| 最大轮数与早停 | 20 轮，连续 3 轮无改善停止 |
| 初始化种子 | 0、1、2 |
| 主方法 | $\lambda=1$ |
| 离线对照 | $\lambda=0$，单独初始化并选模，仅供分析 |

### 5.6 验证与选模

每个种子取选模集 $L_{\rm gain}$ 最小的轮次，同分取 $L_{\rm prob}$ 更小者。再按相同规则选出一个种子。BCE 对照独立执行相同选模规则。只有主模型进入正式运行。

`selection.json` 保存候选、轮次、前缀数、停止与未来正确率 Brier、短期与长期收益 MSE，以及只使用训练集同长度前缀均值的对照。若选模集中某个长度缺少训练样本，长度对照记为 `null`。

按已生成长度和追加跨度分组，记录收益偏差、符号一致率、错转对、对转错和不变次数。`top_gain_lift` 为预测收益最高四分之一的实测平均净收益减去组内全体均值。小样本、重复前缀和大量同分会影响解释。还需在预留题上验证预算分配，因为较低的预测误差未必带来更多正确答案。

## 6. 完整计算示例

### 6.1 两道题如何竞争 32 个 Token

令 $U=32$，$W=Q=16$，$K=8$，单题均还有至少 32 Token。

| 题目 | 立即作答 | 再给 16 | 再给 32 | 16 的净收益 | 32 的净收益 |
|---|---:|---:|---:|---:|---:|
| A | 0.40 | 0.35 | 0.72 | −0.05 | +0.32 |
| B | 0.70 | 0.80 | 0.84 | +0.10 | +0.14 |

给 A 全部 32 的收益为 0.32，给 B 全部 32 为 0.14，各给 16 只有 $-0.05+0.10=0.05$。背包选 A 的 32。A 的执行优先级为 0.32，第一轮只发 16，B 等待。

### 6.2 状态刷新与下一轮授权

若 A 用满 16 后，新的立即作答概率为 0.79，再给 16 为 0.83，当前收益为 0.04。B 没有生成新内容，复用原收益 0.10。剩余预算只有 16，改选 B，最终 A、B 各消耗 16。

若 A 第一轮在第 10 个 Token 自然结束，未用的 6 Token 立即回池，余额变成 22。B 可以获得 16。若 B 用满且仍未结束，余下 6 不足一窗，记录 `below_grid`，按当前结果进入作答阶段。

### 6.3 用真实策略复算

在项目根目录使用 `PYTHONPATH=src .venv/bin/python` 执行。以下假设曲线调用正式的收益转换和求解器，示例只覆盖 32 Token。

```python
from types import SimpleNamespace
from vbl_policies.common.optimization import knapsack, rank_plan
from vbl_policies.common.rolling import ForecastRow
from vbl_policies.live_gain import LiveGainPolicy

policy = LiveGainPolicy(SimpleNamespace(interval=16, cap=32))

def curve(p, free):
    gains = policy.value_row(ForecastRow(p)).curve
    return {0: 0.0, **{16*j: g for j, g in enumerate(gains, 1) if 16*j <= free}}

first = {"A": curve((.40, .35, .72), 32), "B": curve((.70, .80, .84), 32)}
plan = knapsack(first, 32)
assert plan == {"A": 32, "B": 0}
assert rank_plan(first, plan) == ["A"] and min(policy.quantum, plan["A"]) == 16
second = {"A": curve((.79, .83, 1.), 16), "B": curve((.70, .80, .84), 16)}
assert knapsack(second, 16) == {"A": 0, "B": 16}
```

[轮次测试](../../tests/policies/test_live.py)在实际 Runner 上核对相同的两轮授权。[回收与冲突测试](../../tests/policies/test_live_finish.py)覆盖等待、恢复、返回余额和冲突后的缓存复用。

## 7. 代码结构与使用方法

### 7.1 代码职责

| 文件 | 职责 |
|---|---|
| [policy.py](../../src/vbl_policies/live_gain/policy.py) · [factory.py](../../src/vbl_policies/live_gain/factory.py) | 端点校验、净收益转换、模型绑定和装配 |
| [predictor/](../../src/vbl_policies/live_gain/predictor/) · [protocol.py](../../src/vbl_policies/live_gain/protocol.py) | 私有 17 维网络、推断、完整作答协议 |
| [私有准备](../../src/vbl_policies/live_gain/training/__init__.py) · [端点采集](../../src/vbl_policies/common/answer_data.py) | 从已保存的前缀运行补答，独立保存补答与配对评分 |
| [labels.py](../../src/vbl_policies/live_gain/training/labels.py) · [metrics.py](../../src/vbl_policies/live_gain/training/metrics.py) · [trainer.py](../../src/vbl_policies/live_gain/training/trainer.py) | 相对网格、收益损失、诊断、主模型和对照选模 |
| [rolling.py](../../src/vbl_policies/common/rolling.py) · [optimization.py](../../src/vbl_policies/common/optimization.py) | 轮次、观测、缓存、多选背包与排序 |
| [离线回放](../../tools/policies/live_gain/replay.py) | 预留轨迹的配额对照，不参与正式推断 |
| [预测器测试](../../tests/policies/test_live_gain.py) | 标签、损失、协议、权重与回放 |

### 7.2 配置入口

[调度配置](../../configs/policies/live_gain.json)设置 K、Q。[模型与训练配置](../../configs/predictors/live_gain/qwen2.5-1.5b-instruct.json)设置 W、轨迹选取范围、网络和优化参数。[实验目录](../../experiments/gsm8k/qwen2.5-1.5b-instruct/live_gain/)提供 `train.json` 和 `run.json`。公共 `collect.json` 放在实验目录的上一级，六种方法按来源版本复用。权重默认版本为 `study-1`。

### 7.3 运行与接入

按[后端指南](../guides/backend.md#5-在同一请求上读取隐藏状态)准备补丁版 vLLM V1、GPU、模型和数据。在项目根目录执行。

```bash
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
lg="$x/live_gain"
```

#### 小规模复现

脚本将所有试训和验证产物放在项目外的独立临时目录。小样本权重仅限开发分区。

```bash
trial=$(mktemp -d /tmp/vbl-live-gain-XXXXXXXX) || exit 1
root="$trial/artifacts"
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl \
  --version trial --smoke 24 14 --artifact-root "$root"
"$py" scripts/train.py --config "$lg/train.json" --source-version trial \
  --version checked --artifact-root "$root"
"$py" - "$lg/run.json" "$trial/run.json" <<'PY'
import json, sys
from pathlib import Path
source, target = map(Path, sys.argv[1:])
cfg = json.loads(source.read_text())
cfg["base"] = str((source.parent / cfg["base"]).resolve())
cfg["methods"] = [dict(policy="live_gain", predictor_version="checked")]
target.write_text(json.dumps(cfg))
PY
"$py" scripts/run.py --config "$trial/run.json" --artifact-root "$root" \
  --limit 16 --record-level trace --output "$trial/run"
```

`--limit 16` 取开发集前 16 题及第一个生成种子。两档预算分别查看 `runs/live_gain/budget-*/seed-0/` 中的 `workflow_summary.json`、`events/` 和 `evaluation/evaluation_summary.json`。

可选回放使用同一终端变量，首次运行单独生成留出题的补答、评分和前缀特征。按已生成长度分组的对照曲线来自 `selection.json` 中仅用训练题统计的 `age_baseline`。每轮每题只取一条轨迹，按真实 EOS 和选中端点的作答成本结算。使用网格对齐的平均预算以便与 Fixed 比较。检查并汇报后清理本次临时目录。

```bash
key=gsm8k/qwen2.5-1.5b-instruct/live_gain
"$py" -m tools.policies.live_gain.replay \
  --model models/llm/Qwen2.5-1.5B-Instruct \
  --predictor "$root/predictors/$key/checked" --source "$root/trajectories/gsm8k/qwen2.5-1.5b-instruct/trial" \
  --rates 128 192 --capacity 8 --quantum 16 --output "$trial/replay.json"
```

#### 从头采集与训练

正式配置包含 LiveGain、RoundRobin 和 Fixed。初次采集与训练需要未占用的版本目录。已有匹配权重时从运行检查开始。

```bash
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl
"$py" scripts/train.py --config "$lg/train.json"
"$py" scripts/run.py --config "$lg/run.json" --formal --check
"$py" scripts/run.py --config "$lg/run.json" --formal --record-level decision \
  --output results/experiments/live-gain-full
```

#### Python 接入

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

model = Path("models/llm/Qwen2.5-1.5B-Instruct")
root = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/live_gain")
factory = build_factory(
    "live_gain", checkpoint=root / "study-1/predictor.json",
    model_sha256=fingerprint(model_files(model)), quantum=16, capacity=8,
)
```

将 `factory` 作为 `reasoning_policy_factory` 传给 `ReasoningWorkflow`。直接接入时调用方保证实际模型、模板和完整作答协议一致，设置 `finalize_on_policy_finish=True`。实验入口自动检查协议。`cache_predictions=False` 仅用于核对缓存行为。

### 7.4 权重兼容性

`predictor.json` 要求 `model.schema="prefix_gain_v1"`，同目录必须有对应的 `head.safetensors`。加载时核对方法所有者、特征版本、模型文件指纹、网格与权重摘要。`bce_only/` 只供离线对照。旧统计权重及其他方法权重不能加载。

#### 跨预算复用

模型、任务、模板、采样、补答额度、补答方式、策略停止后的行为、评分规则或特征协议改变时，需要匹配的权重。单题上限可在训练覆盖内缩小。平均预算 128 与 192、不同 K 和合法 Q 可共用同一权重。首版要求每题独立保证补答额度，竞争式补答池会耦合不同题的作答结果。

## 8. 实验验证与局限性

### 8.1 验证方法

先运行本方法的单元测试，再用独立开发集检查边界和预算守恒。

### 8.2 结果记录

按[实验指南](../guides/experiments.md)使用本次新生成的完整矩阵，分别报告准确率、直接正确、补答和实耗。

### 8.3 适用条件与局限

- $p_0$ 的偏差会同时影响所有追加跨度。收益符号与排序需要结合长度对照、补答质量和选中请求的实际收益判断。
- 滚动重算会放弃部分长计划，首窗为负时尤其需要观察实际兑现情况。固定轨迹回放无法覆盖后端批次和浮点计算变化。
- 补答输出单独计费。比较效率时还应报告输入 Prefill、观测、预测、求解和整体墙钟时间。
