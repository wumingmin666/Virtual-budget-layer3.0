# GreedyGain · 贪心增益

**每批预测一次，每题一次确定配额。** GreedyGain 估计追加推理预算能让一道题的最终答对概率提高多少，再按每个追加 Token 的平均净收益分配预算。

[方法目录](README.md) · [分配算法](#3-预算分配算法) · [预测器](#4-predictor-设计) · [训练](#5-predictor-训练) · [手算与复现](#6-完整计算示例) · [运行命令](#7-代码结构与使用方法) · [实验结论](#8-实验验证与局限性)

## 1. 方法概述

### 1.1 设计动机

假设 A 题在 16、32、48 Token 时的答对概率依次是 60%、55%、90%。只看下一窗会让 A 停在 16。若还有 32 Token 可用，直接规划到 48 有望提高 30 个百分点。是否值得这样做，还取决于其他题能用这 32 Token 获得多少收益。

### 1.2 核心思想

推理提前结束、生成合法答案和最终答对是三个不同事件。截断后补答可能正确，继续推理也可能改错。GreedyGain 用正式 Workflow 的最终评分学习一条允许下降的成功率曲线，比较当前额度到所有可达端点的平均斜率。

### 1.3 方法属性

| 属性 | GreedyGain |
|---|---|
| 正式标识与调度类 | `greedy_gain` · `GreedyGainPolicy` |
| 目标 | 在批次推理总额内提高最终答对题数的期望 |
| 输入与输出 | 初始 Prompt 与 Query 的 Hidden State → 各预算点的成功概率 |
| 预测与分配 | 请求注册后、首个输出前整批预测一次，贪心规划多轮，最终一次提交全部配额 |
| 在线可见信息 | 输入 Token IDs、预算、上限、注册顺序，无参考答案 |
| 执行 | Fixed 按额执行，提前结束的余额留在池中 |

### 1.4 方法来源


## 2. 问题定义与优化目标

### 2.1 符号定义

| 符号 | 含义 | 默认值或范围 |
|---|---|---|
| $N,B$ | 批次题数、推理总额 | 每批最多 32 题，平均 128 或 192 Token |
| $W,H$ | 预测间隔、训练覆盖上限 | 16、256 |
| $C_i,b_i$ | 单题硬上限、已规划额度 | $W\le C_i\le H$ |
| $h_i$ | 初始输入的最后有效位置向量 | 1,536 维 |
| $Y_{ir}(b)$ | 第 $r$ 条轨迹在预算 $b$ 下最终是否答对 | 0 或 1 |
| $S_i(b),\hat S_i(b)$ | 给定输入的真实成功概率、预测成功概率 | $[0,1]$ |

### 2.2 优化目标

给定最多 $b$ 个推理 Token，若已产生契约认可的答案就直接评分，否则按正式流程尝试一次补答。$S_i(b)=P(Y_i(b)=1\mid h_i)$ 包含这两个来源。希望近似求解

$$
\max_{b_1,\ldots,b_N}\sum_i \hat S_i(b_i).
$$

在同一批配对轨迹上，净收益 $\Delta_i(b,c)=S_i(c)-S_i(b)$ 等于错转对概率减去对转错概率。只统计错转对会高估收益。

### 2.3 预算约束

$$
\sum_i b_i\le B,\qquad b_i\in\{W,2W,\ldots,\lfloor C_i/W\rfloor W\}.
$$

每题保留首窗。$S(0)$ 表示立即补答的成功概率，用于训练和诊断。每题另预留 16 个补答 Token。推理池和补答池独立。预测间隔约束可选配额，后端可分多步执行。

## 3. 预算分配算法

### 3.1 决策输入与候选筛选

先给每题 $W$，令 $R=B-NW$。对每题枚举所有更大的网格端点 $c$，要求 $c\le C_i$ 且 $c-b_i\le R$。每轮都重新筛选，防止余额缩小后继续使用已不可行的跨度。

### 3.2 从预测曲线计算优先级

每个候选的得分和单题优先级为

$$
g_i(b_i,c)=\frac{\hat S_i(c)-\hat S_i(b_i)}{c-b_i},
\qquad P_i=\max_{c\text{ 可行}}g_i(b_i,c).
$$

分子包含从当前到目标端点的全部涨跌，分母使用完整追加配额。提前 EOS 后不再将余额发给其他题，因此规划时不能提前折扣这笔成本。得分 0.009375 表示每追加一个 Token 平均提高 0.9375 个百分点。

### 3.3 排序与授权

只接受严格正得分。不同题同分按注册顺序，同题同分取更短跨度。选中后直接把 $b_i$ 更新到 $c$，扣减全部跨度。中间窗口无需逐个通过正收益检查。完成规划后调用 `fixed_plan`，归档方法仍为 `greedy_gain`。

### 3.4 算法伪代码

```text
曲线 ← 批量预测(所有请求的实际输入 IDs)
每题额度 ← W
余额 ← B − N × W
当余额 ≥ W
    按题目注册顺序和目标端点升序枚举可行候选
    选择单位净收益最高的正收益候选 (i, c)
    若不存在则停止
    余额 ← 余额 − (c − 额度[i])
    额度[i] ← c
返回完整 Fixed 配额表
```

### 3.5 边界情况

| 情况 | 处理 |
|---|---|
| 总额不足首窗、单题上限小于首窗或超出覆盖范围 | 在创建推理池前拒绝 |
| 窗口与训练间隔不一致 | 拒绝加载 |
| 上限不对齐 | 只使用上限内的完整网格点 |
| 全部净收益非正或剩余不足一窗 | 保留未规划余额 |
| 提前 EOS | 归还未消费配额，其他题额度不变 |
| 预测含非有限值或概率越界 | 报错，不生成替代曲线 |

### 3.6 计算复杂度与额外开销

令 $K=H/W$，成功追加 $J$ 次。扫描候选耗时 $O((J+1)NK)$，曲线占用 $O(NK)$，且 $J\le N(K-1)$。生成后端执行初始 Prefill，预测头对整批末位向量前向一次，后续生成复用已保存的待采样状态。

## 4. Predictor 设计

### 4.1 预测目标

同时估计 $0,16,\ldots,256$ 这 17 个预算端点的答对概率。任意跨度都由两个端点相减，因此 $\Delta(a,b)+\Delta(b,c)=\Delta(a,c)$。无需另一个收益头。

### 4.2 输入特征

按实际聊天模板渲染 Prompt 和 Query，直接使用 Workflow 提交的 Token IDs。线上由 vLLM 在初始 Prefill 后获取 Qwen2.5-1.5B-Instruct 的末位状态。离线 [PromptEncoder](../../src/vbl_policies/greedy_gain/training/encoder.py) 使用注意力掩码定位相同的最后一个有效输入位置，提取最后一层最终归一化后、词表投影前的向量。每题提取一次，离线按模型指纹、协议、特征版本与输入 IDs 缓存 BF16 向量。

### 4.3 网络结构

| 层 | 输出形状 | 说明 |
|---|---|---|
| 初始 Hidden State | $N\times1536$ | 缓存 BF16，预测头输入 FP32 |
| Linear → GELU → Dropout | $N\times128$ | Dropout 0.1，仅训练开启 |
| Linear | $N\times17$ | 各预算点 logits |
| Sigmoid | $N\times17$ | 各端点分别映射为概率 |

默认预测头 198,929 个可训练参数。基础模型参数不更新。

### 4.4 输出定义

同一条轨迹可以在多个预算点答对，输出之和没有归一化约束。某些短前缀会干扰补答，网络允许相邻概率下降。在线禁止用真实评分选择端点。

### 4.5 与 Policy 的交互

`prepare` 在注册前检查每题上限和总额能否覆盖所有首窗。注册后用 `observations(context)` 获取初始状态，核验位置为每题输入长度减 1。`batch_success(states, caps)` 用 CPU 上的 FP32 预测头一次返回完整曲线。Policy 按每题上限裁剪候选，保留 `S(0)` 和中间的负增量。通过 `DeferredFixed` 原子提交全部配额，成功后逐题归档 `allocation`。提前 EOS 只回收额度。平均预算 128 和 192 共用权重。规划后不重新提取 Hidden State。

## 5. Predictor 训练

### 5.1 数据划分

| GSM8K 分区 | 题数 | 每题采样 | 轨迹数 |
|---|---:|---:|---:|
| 训练 | 6,000 | 20 | 120,000 |
| 选模 | 400 | 20 | 8,000 |
| 独立回放 | 300 | 20 | 6,000 |
| 测试 | 1,319 | 不参与训练 | — |

验证集按样本 ID 排序，前 4/7 用于选模，余下用于回放。不同策略统一原题划分，GreedyGain 读取共享原始轨迹，单独持有补答、评分、初始特征和权重。

### 5.2 读取轨迹与准备端点评分

[公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)控制库容量和根种子。[训练入口](../../experiments/gsm8k/qwen2.5-1.5b-instruct/greedy_gain/train.json)的 `trajectory_version` 默认选择 `raw-v1`，`version` 默认发布 `study-1`。本方法通过 `data.draws_per_question` 和 `data.hard_cap` 选取每题前 20 条、每条最多 256 Token。已有相同原始库时跳过采集，直接执行训练。`--prepare-only` 只准备本方法的数据。详见[共享轨迹使用指南](../guides/shared-trajectories.md)。

`derived` 中的[端点补答和评分](../../src/vbl_policies/common/answer_data.py)按方法隔离。仅改变评分规则时可复用补答。两个 Gain 方法使用相同的基础轨迹和补答配置，仍会分别运行补答，结果可能有差异。`probe_cost` 记录构建当前端点所需的实际成本。

每条推理轨迹只生成一次，温度 0.7、top-p 0.95、上限 256，允许自然 EOS。公共采集根种子 1301，按题目和采样编号等信息确定逐条种子。每个预算点截取原始 Token IDs 前缀，按正式 Answer Contract 解析。

1. 已有合法答案直接评分，即使错误也不重试。
2. 否则批量执行一次约束补答，温度 0，上限 16。补答仍无效计错。引擎错误或无效参考答案中止准备。
3. 同题零预算输入只补答一次。EOS 后沿用首个覆盖结束位置的评分和逻辑成本。补答与评分分批保存。中断后重新执行相同的准备或训练命令即可续算。

公共库共 134,000 条轨迹。训练与选模只处理 128,000 条，共 2,176,000 个逻辑端点。其余 6,000 条留给独立回放。评分向量、答案来源和补答成本写入私有目录。`requests` 记录实际补答请求数。回放时按所选端点的逻辑补答成本记账。

### 5.3 从轨迹构造软标签

$$
y_i(b)=\frac{1}{20}\sum_{r=1}^{20}Y_{ir}(b),\qquad
y_i(c)-y_i(b)=\frac{n_{0\to1}-n_{1\to0}}{20}.
$$

例如 16 Token 时答对 8 次，32 Token 时答对 9 次，其中 4 次错转对、3 次对转错。标签从 0.40 升到 0.45，净收益只有 0.05。保留配对矩阵可分辨频繁反转和始终不变。单题观察值间隔为 5 个百分点，零收益样本仍参与训练。

### 5.4 损失函数

用 17 个端点的平均软标签二元交叉熵约束绝对概率。令 $e(b,c)=[\hat S(c)-\hat S(b)]-[y(c)-y(b)]$，按题计算

$$
L_\Delta=\tfrac12\operatorname{mean}_{c-b=W}e^2+
\tfrac12\operatorname{mean}_{c-b>W}e^2,
\qquad L=L_{\rm BCE}+\lambda L_\Delta.
$$

收益项只取 $16\le b<c\le256$。15 对相邻端点与 105 对跨窗端点各占一半。零预算只参加 BCE。差值监督改变误差权重，不增加独立样本数。

### 5.5 训练超参数

| 参数 | 默认值 |
|---|---|
| 优化器 | AdamW，学习率 0.0003，权重衰减 0.01 |
| 批次 | 128 道题，20 条轨迹合成一个软标签向量 |
| 最大轮数与早停 | 50 轮，连续 5 轮无改善停止 |
| 初始化种子 | 0、1、2，共用本方法的采样集与特征 |
| 主模型与离线对照 | $\lambda=1$ 和 $\lambda=0$，分别训练和选模 |

### 5.6 验证与选模

各组按选模集 $L_\Delta$ 最小选择轮次和种子，同分取 BCE 更小者。仅主模型进入正式推断。检查 `selection.json` 中各端点均值、MAE、各收益区间的错转对和对转错计数、预测标准差、收益偏差、符号一致率及四分位实际收益。`top_gain_lift` 为预测收益最高四分之一的实测净收益减去全体均值。值越高，越能区分值得追加的题。小样本和大量同分会影响排序解释。

## 6. 完整计算示例

### 6.1 两道题竞争 32 个追加 Token

设 $B=64$、$W=16$、两题上限均为 48。先规划 16 + 16，余额为 32。预测值为

| 题目 | 0 | 16 | 32 | 48 |
|---|---:|---:|---:|---:|
| A | 0.20 | 0.60 | 0.55 | 0.90 |
| B | 0.10 | 0.40 | 0.50 | 0.56 |

| 候选 | 净收益 | 追加成本 | 单位收益 |
|---|---:|---:|---:|
| A 16 → 32 | −0.05 | 16 | −0.003125 |
| **A 16 → 48** | **0.30** | **32** | **0.009375** |
| B 16 → 32 | 0.10 | 16 | 0.006250 |
| B 16 → 48 | 0.16 | 32 | 0.005000 |

A 直接到 48，B 保留 16，规划余额 0，预测答对数为 $0.90+0.40=1.30$。若只看相邻窗口，会连续选 B 两次，结果为 $0.60+0.56=1.16$。若总额降到 48，追加余额仅 16，长跨度不可行，选 B 到 32。

### 6.2 授权、消耗和余额

按总额 64 的方案，假设 A 在第 10 个 Token 结束，B 仍需更多推理。

| 题目 | 授权 | 消耗 | 归还 |
|---|---:|---:|---:|
| A | 48 | 10 | 38 |
| B | 16 | 16 | 0 |
| 合计 | 64 | 26 | 38 |

B 不会获得 A 退回的 38 Token。如需补答，从各自独立的补答额度扣除。

### 6.3 用真实策略复算

在项目根目录以 `PYTHONPATH=src .venv/bin/python` 运行。示例直接提供假设曲线，调用正式分配函数，无需模型。

```python
from vbl_policies.greedy_gain import allocate

curves = {"A": (.20, .60, .55, .90), "B": (.10, .40, .50, .56)}
assert allocate(curves, 64, 16) == {"A": 48, "B": 16}
assert allocate(curves, 48, 16) == {"A": 16, "B": 32}
```

[Fake 执行测试](../../tests/policies/test_greedy_gain.py)进一步核对一次预测、提前结束和额度不再发放。

## 7. 代码结构与使用方法

### 7.1 代码职责

| 文件 | 职责 |
|---|---|
| [policy.py](../../src/vbl_policies/greedy_gain/policy.py) | 可行端点、单位净收益、完整配额 |
| [predictor/](../../src/vbl_policies/greedy_gain/predictor/) | 预测头、权重校验、批量推断 |
| [protocol.py](../../src/vbl_policies/greedy_gain/protocol.py) | 任务、生成、补答、评分协议指纹 |
| [私有准备](../../src/vbl_policies/greedy_gain/training/__init__.py) | 读取原始轨迹、批量端点补答、去重与逻辑成本 |
| [labels.py](../../src/vbl_policies/greedy_gain/training/labels.py) | 配对矩阵校验、转变统计 |
| [trainer.py](../../src/vbl_policies/greedy_gain/training/trainer.py) | 训练、选模、曲线诊断、权重导出 |
| [Workflow 前缀分支](../../src/vbl_workflows/probe.py) | 从真实 Token IDs 构造可交给正式补答流程的结果 |
| [公共采集](../../src/vbl_experiments/trajectories/collector.py)、[训练准备](../../src/vbl_experiments/training/preparation.py) | 前者生成原始轨迹，后者核对来源、管理私有缓存并发布权重 |
| [可选回放工具](../../tools/policies/greedy_gain/replay.py) | 对照和预算诊断，在线运行不导入 |

### 7.2 配置入口

[预测器参数](../../configs/predictors/greedy_gain/qwen2.5-1.5b-instruct.json)定义轨迹选取范围、网络和优化参数。[策略参数](../../configs/policies/greedy_gain.json)的 `window` 必须与 `interval` 一致。[实验目录](../../experiments/gsm8k/qwen2.5-1.5b-instruct/greedy_gain/)下的三个配置共用 [GSM8K 设置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/base.json)。运行配置包含 GreedyGain、RoundRobin 和 Fixed。

### 7.3 运行与接入

线上要求[补丁版 vLLM V1 的单模型观测能力](../guides/backend.md#5-在同一请求上读取隐藏状态)。实验入口自动核对基础模型指纹。Python 接入将原来的 `encoder=...` 改为 `model_sha256=...`，传入实际生成模型的文件摘要。推断时只加载本方法的预测头，`training/encoder.py` 仅供离线提取与对照。首轮观测缺失、行顺序或位置异常、宽度或精度不匹配时直接报错。

#### 小规模复现

按[实验指南](../guides/experiments.md)准备模型、数据和补丁版 vLLM。从项目根目录在同一终端执行。GreedyGain 需要真实前缀和完整补答，使用 `--engine vbl`。

```bash
export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
gg="$x/greedy_gain"
trial=$(mktemp -d /tmp/vbl-gain-XXXXXXXX)
root="$trial/artifacts"
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl \
  --artifact-root "$root" --smoke 8 4
"$py" scripts/train.py --config "$gg/train.json" --artifact-root "$root"
"$py" scripts/run.py --config "$gg/run.json" --artifact-root "$root" \
  --limit 4 --output "$trial/test"
```

临时根内沿用配置的版本名 `study-1`，与正式目录隔离。`--limit` 只用首个实验种子。试训权重不能用于全量运行。完成回放、核对与汇报后清理本次 `$trial`。

#### 可选回放

```bash
suffix=gsm8k/qwen2.5-1.5b-instruct/greedy_gain/study-1
"$py" -m tools.policies.greedy_gain.replay \
  --predictor "$root/predictors/$suffix" \
  --source "$root/trajectories/gsm8k/qwen2.5-1.5b-instruct/raw-v1" \
  --output "$trial/replay.json" --rates 128 192
```

首次回放单独准备留出题的补答、评分和特征。回放只读取预留题，按原题顺序重新分批。每轮取每题对应的一条轨迹，比较两种损失与两种分配规则、Fixed、训练集平均曲线和批内打乱主模型配额。JSON 中的题数和 Token 总量按轮取平均，`jumps` 和 `cross_jumps` 统计生成前的规划动作。打乱方案每轮改变排列，保留每批总额及配额集合。回放只支持网格上的平均预算。

#### 正式采集、训练与运行

```bash
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl
"$py" scripts/train.py --config "$gg/train.json" --version study-1
"$py" scripts/run.py --config "$gg/run.json" --formal --check
"$py" scripts/run.py --config "$gg/run.json" --formal --output results/experiments/greedy-gain-full
```

正式运行前确认资源根指向正式目录。默认产物按 `artifacts/{trajectories,features,predictors}/gsm8k/qwen2.5-1.5b-instruct/greedy_gain/study-1/` 分开存放。已有完整版本不会覆盖。若采用新版本名，同步调整 `run.json` 的 `predictor_version`。实验入口要求完整的预测器发布目录。

#### Python 接入

使用实验工厂可自动核对协议。自行接入时，先用实际文件计算模型指纹，再将工厂传给 `ReasoningWorkflow` 的 `reasoning_policy_factory`。调用方负责保持任务、补答与评分配置一致。

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

model_dir = Path("models/llm/Qwen2.5-1.5B-Instruct")
folder = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/greedy_gain/study-1")
factory = build_factory(
    "greedy_gain", checkpoint=folder / "predictor.json", window=16,
    model_sha256=fingerprint(model_files(model_dir)),
)
```

### 7.4 权重兼容性

加载时检查归属、结构版本、特征、基础模型和权重校验和。旧人工特征权重无法加载。实验入口还核对任务、采样、补答、评分、后端与精度。更换模型、聊天模板或答案规范后应重新采样和训练。平均预算可以变化，单题上限可在 16～256 内缩小，超出范围需重新训练。

## 8. 实验验证与局限性

### 8.1 验证方法

先运行本方法的单元测试，再用独立开发集检查边界和预算守恒。

### 8.2 结果记录

按[实验指南](../guides/experiments.md)使用本次新生成的完整矩阵，分别报告准确率、直接正确、补答和实耗。

### 8.3 适用条件与局限

- 首窗约束可能浪费直接补答就能答对的题目的预算。
- 平均斜率贪心可能先消耗短跨度预算，错过需要更多余额的高总收益方案，不保证全局最优。
- 端点误差相减可能改变小收益的符号。验证时要同时检查校准、排序和回放正确率。
- 20 次抽样存在噪声。配对轨迹共享题目和前缀，不能把所有端点当作独立样本。回放也无法替代真实后端的完整运行。
