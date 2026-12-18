# KnapsackFinish · 背包完成

**每批预测一次，求解一次，每题至多授权一次。** KnapsackFinish 用自然完成概率为整批请求选择固定推理配额。即使某道题提前结束，也不会把回收的 Token 发给其他题。

[方法目录](README.md) · [分配算法](#3-预算分配算法) · [预测器](#4-predictor-设计) · [训练](#5-predictor-训练) · [算例](#6-完整计算示例) · [运行](#7-代码结构与使用方法) · [验证](#8-实验验证与局限性)

## 1. 方法概述

### 1.1 设计动机

同样的 128 个推理 Token 可以均分给四道题，也可以集中给两道题。如果许多请求需要较长的连续推理才能自然结束，后一种分配可能完成更多题。这个论文基线用来检验初始预测能否帮助整批分配，排除在线续额和回收再分配的影响。

### 1.2 核心思想

把每道题视为一组可选预算。每组选择一个长度，成本为该长度，价值为在该长度内自然结束的概率。在不超过总预算的条件下最大化所有题目的价值之和。求解结果直接作为固定配额。

### 1.3 方法属性

| 属性 | 取值 |
|---|---|
| 方法标识 | `knapsack_finish`，入口 `KnapsackFinishPolicy.prepare()` |
| 目标 | 提高推理阶段预计自然完成题数 |
| 决策时机 | 请求注册后、首个输出前，整批一次 |
| 输入 | 实际 Prompt 与 Query 的 Hidden States、推理总额和单题上限 |
| 输出 | 每个请求的完整推理配额，允许为零 |
| 推理时依赖 | 本方法独立训练的预测头及匹配的基础模型，无需参考答案 |
| 当前状态 | 已实现，需独立训练并验证 |

### 1.4 方法来源与对照

方法沿用项目早期 Matched Knapsack 的多选背包思路，采用一次性分配方案 A。与 Fixed 对照时，两者均不再分配余额，主要区别是均分与预测规划。与 [GreedyFinish](greedy_finish.md) 对照时，预测器、分配算法和预算回收方式都不同。

## 2. 问题定义与优化目标

### 2.1 符号

| 符号 | 含义 | GSM8K 设置 |
|---|---|---|
| $N$ | 实际批内题数 | 最多 32 |
| $B$ | 整批推理 Token 总额 | $N$ 乘以 128 或 192 |
| $C_i$ | 单题推理上限 | 256 |
| $H,\Delta$ | 预测覆盖长度和分箱宽度 | 256、16 Token |
| $T_i$ | 首次自然 EOS 的输出长度，包含 EOS | 只观测到 $H$ |
| $F_i(t)$ | 给定题目后，在长度 $t$ 内自然完成的概率 | 16 个预测端点 |
| $b_i$ | 求解器为该题确定的配额 | 0 或可达的预测端点 |

### 2.2 优化目标

令 $\mathcal B_i=\{0,\Delta,2\Delta,\ldots,\lfloor\min(C_i,B)/\Delta\rfloor\Delta\}$，并定义 $F_i(0)=0$。使用模型估计的概率求解

$$
\max_{b_i\in\mathcal B_i}\sum_{i=1}^N F_i(b_i)
\quad\text{subject to}\quad\sum_i b_i\le B .
$$

每题的完成指示变量的期望就是完成概率。由期望的线性性，预计总完成数可以相加，无需假设各题独立。达到上限时恰好生成 EOS 算完成，截断和后续补答不算自然完成。最终正确率单独评分。

### 2.3 预算约束

规划按完整配额计成本。正常情况下实际消耗为 $\min(T_i,b_i)$，可小于配额。整批未用余额等于规划时未分出的部分加上执行后回池的部分。GSM8K 为每题另留最多 16 Token 做一次受约束补答，推理和补答额度独立。

## 3. 预算分配算法

### 3.1 输入

批次工厂按成员顺序读取实际输入 Token IDs，每题产生一条单调 CDF，结合每题硬上限与推理总额构建候选选项。预测窗口只决定可选配额的分辨率。该方法没有 `quantum` 和 `capacity` 参数，后端的批大小和驻留限制仍生效。

### 3.2 精确多选背包

令 $D_i(s)$ 为前 $i$ 道题恰好分配 $s$ 个 Token 时的最大预期完成数。初始化 $D_0(0)=0$，其余不可达状态为负无穷。状态转移为

$$
D_i(s)=\max_{b\in\mathcal B_i,\ b\le s}\{D_{i-1}(s-b)+F_i(b)\}.
$$

最终在所有 $s\le B$ 中取最大值。实现只存可达的总成本，且每组会剔除比更便宜选项价值更低或相同的方案。总价值相同时选总成本较低的方案。两项都相同时，按批内顺序选择配额向量中字典序较大者，即第一个产生差异的请求优先拿到更多额度。

### 3.3 配额如何执行

[分配代码](../../src/vbl_policies/knapsack_finish/policy.py)在注册请求前检查批次和预测覆盖范围。正预算池先对全部请求进行初始观测，再由 [DeferredFixed](../../src/vbl_policies/preparation.py) 把正配额的 `Grant` 和零配额的 `Finish(Reason.BUDGET)` 放进同一计划。仅在提交成功后绑定完整配额表。冲突时丢弃提案，在新快照上重试。已执行的配额不会因 EOS 或后续回调重新求解。

零配额请求可能已做一次观测 Prefill，但推理授权和输出都为 0，仍可补答。若整池总预算为 0，所有配额在注册前即可确定，直接走零配额路径。核验分配时统计每题 `grant_count`，另看 `allocation`、`prefill_count`、`recycled` 和实际输出。

### 3.4 伪代码

```text
批次开始
    注册请求并从生成后端观测每题最后一个有效输入位置
    F ← 本方法的预测头批量计算完成曲线
    对每个请求 i
        候选 ← (0, 0) 和所有可达端点 (b, Fᵢ(b))
    配额 ← 在预算 B 内求解一次多选背包
    固定整批配额

执行推理
    对零配额请求提交 Finish，推理输出为 0
    每个正配额请求一次获得完整配额
    自然结束或耗尽额度后停止，余额留在池内
    由 Workflow 对缺少有效答案的请求按任务规则补答
```

### 3.5 边界情况

- 总额为零、低于一个窗口或所有可行选项的价值都为零时，所有配额均为零。
- 上限或余额不足一个整窗时，只采用不超过限制的端点。例如只剩 15 Token 且窗口为 16 时，这 15 Token 留在池内。
- 上限超过训练覆盖范围、曲线非单调、含非有限值或模型不匹配时拒绝运行。
- 提前 EOS 只回收余额，不触发新的分配。未获得推理预算的题仍纳入全体样本的最终评分。

### 3.6 复杂度

设每题最多有 $J=1+H/\Delta$ 个选项，单层最多有 $S=1+\lfloor B/\Delta\rfloor$ 个可达成本状态。求解器每批最多检查 $O(NSJ)$ 次转移。当前 Python [求解器](../../src/vbl_policies/common/optimization.py)还为状态保存前缀配额元组，复制和比较元组每次最坏为 $O(N)$，相邻两层的路径存储为 $O(NS)$。每批另有一次初始观测与一次预测头前向。

## 4. Predictor 设计

### 4.1 预测目标

预测从首个输出 Token 到首次 EOS 的长度分布。预测器输入中没有平均预算、参考答案、其他请求的状态或中途推理前缀。

### 4.2 输入特征

冻结 Qwen2.5-1.5B-Instruct，按实际模板渲染输入。线上由 vLLM 从本次请求的 Prefill 读取最终归一化后、词表投影前的最后一层隐藏状态。位置为实际输入长度减 1。离线 [PromptEncoder](../../src/vbl_policies/knapsack_finish/training/encoder.py) 以相同 IDs 和有效长度取位，排除右侧 padding。每题得到 1,536 维 BF16 向量，训练及预测头计算使用 FP32。

### 4.3 网络结构

| 操作 | 每题输出 | 用途 |
|---|---:|---|
| Linear(1536, 128) + GELU | 128 | 学习题目表征与完成时间的非线性关系 |
| Dropout(0.1) | 128 | 仅训练时启用 |
| Linear(128, 17) | 17 | 互斥类别的 logits |
| Softmax，前 16 类累加 | 16 | 各预算端点的累计完成概率 |

共 198,929 个可训练参数。KnapsackFinish 与 GreedyFinish 只共用原始轨迹。两者独立计算输入特征、完成长度标签并各自选模。

### 4.4 输出定义

前 16 类对应首次 EOS 落在 1～16、17～32、…、241～256。第 17 类表示生成到 256 仍未自然结束。设 Softmax 概率为 $p_{ik}$，则

$$
F_i(16m)=\sum_{k=1}^{m}p_{ik},\qquad 1\le m\le16 .
$$

先对全部 17 类归一化，保留 $F_i(256)=1-p_{i,17}$。否则会高估长预算的收益。

### 4.5 与 Policy 的交互

`batch_cdf(states, caps)` 一次返回整批曲线。`prepare` 返回延后分配的会话，首轮决策在后端观测完成后求解。初始预测和求解用时分别记录在 `prediction_seconds` 与 `solve_seconds` 中。

## 5. Predictor 训练

### 5.1 数据划分

正式配置使用 GSM8K 的 6,000 道训练题。700 道验证题按 ID 排序，前 400 道用于选模，余下 300 道只用于独立回放。64 道开发题、709 道校准题和 1,319 道测试题不参与训练与选模。

### 5.2 轨迹采集

[公共采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json)控制库容量和根种子。[训练入口](../../experiments/gsm8k/qwen2.5-1.5b-instruct/knapsack_finish/train.json)的 `trajectory_version` 默认选择 `raw-v1`，`version` 默认发布 `study-1`。本方法通过 `data.draws_per_question` 和 `data.hard_cap` 选取每题前 20 条、每条最多 256 Token。已有相同原始库时跳过采集，直接执行训练。`--prepare-only` 只准备本方法的数据。详见[共享轨迹使用指南](../guides/shared-trajectories.md)。

公共根种子为 1301，按数据集、分区、题目 ID 与采样编号确定逐条种子。温度 0.7，top-p 0.95，每次最多 256 Token，保留自然 EOS。从公共记录中读取输入 IDs、种子、长度和 EOS 标记，无需补答和评分。全量配置对应 120,000 条训练轨迹、8,000 条选模轨迹和 6,000 条回放轨迹。

### 5.3 标签构造

每题各类出现次数除以 20，得到一份 17 维软标签 $y_i$。恰在 256 产生 EOS 进入第 16 类，满 256 未 EOS 进入第 17 类。假设 20 次采样中 5 次在第 8 区间结束、12 次在第 16 区间结束、3 次截断，三个标签分量依次为 0.25、0.60、0.15。采样不足、同题种子重复或未达上限就异常截断的记录会被拒绝。

### 5.4 损失函数

对批内 $n$ 道题使用等权软标签交叉熵。每题只占一行，训练中冻结基础模型。

$$
\mathcal L=-\frac1n\sum_{i=1}^{n}\sum_{k=1}^{17} y_{ik}\log p_{ik}.
$$

### 5.5 训练超参数

| 参数 | 配置 |
|---|---|
| 优化器 | AdamW，学习率 0.0003，权重衰减 0.01 |
| 批大小 | 每批 128 题，每轮打乱 |
| 隐藏层 | 128 维，GELU，Dropout 0.1 |
| 初始化种子 | 0、1、2，各自独立拟合 |
| 训练轮次 | 最多 50 轮，连续 5 轮选模指标未严格下降即早停 |

### 5.6 验证与选模

背包直接比较不同题目、不同长度的累计概率，因此使用 16 个端点的平均 Brier 分数进行早停和选模。令 $r_i(t)$ 为该题在端点 $t$ 内自然结束的实测比例。对每题每个端点计算

$$
r_i(t)(1-F_i(t))^2+(1-r_i(t))F_i(t)^2 .
$$

这等于逐条轨迹二元事件的平均平方误差。再对题目和端点平均，每个种子保存分数最低的轮次，三个种子中取最低分者。NLL 仅辅助报告。`selection.json` 还记录在已生成 64、128、192 个 Token 后继续 16、32、64 个 Token 的条件 Brier 和有效观测数。这些指标仅供诊断，不触发续额或参与选模。

## 6. 完整计算示例

四题共享 128 Token，单题上限 64，窗口 16。假设得到以下 CDF。

| 请求 | F(16) | F(32) | F(48) | F(64) |
|---|---:|---:|---:|---:|
| A | 0.05 | 0.20 | 0.50 | 0.95 |
| B | 0.05 | 0.15 | 0.45 | 0.90 |
| C | 0.05 | 0.15 | 0.30 | 0.65 |
| D | 0.02 | 0.10 | 0.20 | 0.50 |

均分 32 的预计完成数为 $0.20+0.15+0.15+0.10=0.60$。背包解为 $64+64+0+0$，预计完成数 $0.95+0.90=1.85$。从项目根目录以 `PYTHONPATH=src python3` 运行下例。

```python
from vbl_policies import Member, PolicyBatch
from vbl_policies.knapsack_finish import allocate

batch = PolicyBatch(tuple(Member(s, s, 64) for s in "ABCD"), 128, 2048)
curves = [(0.05, 0.20, 0.50, 0.95), (0.05, 0.15, 0.45, 0.90),
          (0.05, 0.15, 0.30, 0.65), (0.02, 0.10, 0.20, 0.50)]
assert allocate(batch, curves, 16) == {"A": 64, "B": 64, "C": 0, "D": 0}
```

若 A 在第 24 个 Token 结束，B 在第 50 个 Token 结束，账本如下。

| 请求 | 授权次数 | 完整配额 | 实际消耗 | 回池 |
|---|---:|---:|---:|---:|
| A | 1 | 64 | 24 | 40 |
| B | 1 | 64 | 50 | 14 |
| C、D | 0 | 0 | 0 | 0 |
| 总计 | 2 | 128 | 74 | 54 |

最终自然完成 2 题。即使剩余的 54 Token 足以再运行一道题，也不启动第二次背包求解。这个算例同时由[工作流测试](../../tests/policies/test_knapsack_finish.py)核验。

## 7. 代码结构与使用方法

### 7.1 代码职责

- [policy.py](../../src/vbl_policies/knapsack_finish/policy.py) 负责预检、批预测、候选长度和一次性配额。
- [predictor/](../../src/vbl_policies/knapsack_finish/predictor/) 负责预测头、权重校验与推断。
- [training/](../../src/vbl_policies/knapsack_finish/training/) 负责轨迹选取、标签、特征缓存、训练、早停和选模。
- [protocol.py](../../src/vbl_policies/knapsack_finish/protocol.py) 定义任务、推理采样、模型精度与后端的协议指纹。

### 7.2 配置入口

[策略配置](../../configs/policies/knapsack_finish.json)只需方法 ID。[预测器配置](../../configs/predictors/knapsack_finish/qwen2.5-1.5b-instruct.json)定义选取范围和训练参数。[实验目录](../../experiments/gsm8k/qwen2.5-1.5b-instruct/knapsack_finish/)中的训练和运行配置分别指定原始库和发布权重。环境与资源布局见[实验指南](../guides/experiments.md)。

### 7.3 运行与接入

线上要求[补丁版 vLLM V1 的单模型观测能力](../guides/backend.md#5-在同一请求上读取隐藏状态)。实验入口自动核对基础模型指纹。Python 接入将原来的 `encoder=...` 改为 `model_sha256=...`，传入实际生成模型的文件摘要。推断时只加载本方法的预测头，`training/encoder.py` 仅供离线提取与对照。首轮观测缺失、行顺序或位置异常、宽度或精度不匹配时直接报错。

从项目根运行。以下命令用于首次创建正式 study-1。已有匹配权重时跳过采集和训练。采集和真实生成需要 GPU。

```bash
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=.deps/vllm:src
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
kf="$x/knapsack_finish"
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl
"$py" scripts/train.py --config "$kf/train.json" --version study-1
"$py" scripts/run.py --config "$kf/run.json" --formal --check
trial=$(mktemp -d /tmp/vbl-trial.XXXXXXXX) || exit 1
"$py" scripts/run.py --config "$kf/run.json" --limit 39 --record-level decision \
  --output "$trial/knapsack-finish-39"
```

[小样本试训](../guides/experiments.md#4-共享采集独立训练与选模)时，采集追加 `--smoke 32 16`，采集用 `--version raw-trial`，训练用 `--source-version raw-trial --version trial1`。在项目外的临时目录复制一份 `run.json`，将 `base` 改成实际公共配置的绝对路径，各步骤指定临时 `--artifact-root`，将 KnapsackFinish 的 `predictor_version` 改为试训版本，预检和运行时均加 `--limit 39`。小样本权重禁止用于全量实验。正式 study-1 将 `--limit 39` 换成 `--formal` 并使用新的输出目录即可执行 3 种方法 × 2 档预算 × 3 个种子的全量对照。

应用中可直接创建工厂，再传给 `ReasoningWorkflow` 的 `reasoning_policy_factory` 参数。直接调用时由调用方保证模板与采样协议一致。

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

model = Path("models/llm/Qwen2.5-1.5B-Instruct")
root = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/knapsack_finish")
factory = build_factory("knapsack_finish", checkpoint=root / "study-1/predictor.json",
                        model_sha256=fingerprint(model_files(model)))
```

### 7.4 权重兼容性

权重只属于本方法及其基础模型。推理上限不超过训练覆盖长度时，可以更换平均预算和硬上限。缩短上限只截取可达端点，无需重新归一化。更换基础模型、模板、推理采样协议或分箱时要使用匹配的权重。旧统计特征权重不能加载。

## 8. 实验验证与局限性

### 8.1 验证方法

先运行本方法的单元测试，再用独立开发集检查边界和预算守恒。

### 8.2 结果记录

按[实验指南](../guides/experiments.md)使用本次新生成的完整矩阵，分别报告准确率、直接正确、补答和实耗。

### 8.3 局限性

- 背包只保证给定预测曲线和离散选项下的最优值。窗口内的实际完成时刻与预测误差会影响收益。
- 预算可能集中到少数题目，提前结束会降低推理利用率。与动态方法比较时应同时报告初始总额、实际消耗、零配额率和补答消耗。
- 自然结束与最终答对是不同指标。补答会改变最终准确率。初始观测也会为最终零配额的请求消耗输入计算和驻留容量。
