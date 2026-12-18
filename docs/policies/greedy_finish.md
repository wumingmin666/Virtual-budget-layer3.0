# GreedyFinish · 贪心完成

**每批只预测一次，每轮重新排序。** GreedyFinish 估计每道题还需要多少推理 Token 才会自然结束，再把下一片预算优先给单位期望成本下完成收益最高的请求。

[方法目录](README.md) · [分配算法](#3-预算分配算法) · [预测器](#4-predictor-设计) · [训练](#5-predictor-训练) · [手算与复现](#6-完整计算示例) · [运行命令](#7-代码结构与使用方法) · [实验结论](#8-实验验证与局限性)

## 1. 方法概述

### 1.1 设计动机

如果只剩 48 个 Token，A 题在接下来 16 个 Token 内结束的概率是 40%，B 题只有 20%，应该先给谁？如果 B 题在 32 个 Token 内结束的概率达到 80%，值得先给 B 一片。第 6 章用这两道题演示为什么先选 B，以及什么时候应该改选 A。

### 1.2 核心思想

一条请求提前结束时，未使用的额度会回到预算池。因此，比较两道题时既要考虑追加推理能带来的完成概率，也要估计实际会花掉多少 Token。GreedyFinish 对每题比较多个追加长度，取最高的完成概率与期望消耗之比，再跨题排序。实际只授权一个时间片，下一轮根据新的消耗和余额重新计算。

### 1.3 方法属性

| 属性 | GreedyFinish |
|---|---|
| 正式标识与调度类 | `greedy_finish` · `GreedyFinishPolicy` |
| 优化目标 | 提高固定推理总预算内的自然完成题数 |
| 预测时机 | 每批开始时一次，后续决策不重新运行网络 |
| 输入与输出 | Prompt 与 Query 的最后一个有效输入位置的 Hidden State → 首次 EOS 的长度分布 |
| 分配方式 | 动态、可续额、提前结束回收余额 |
| 运行时可见信息 | 初始预测、当前预算与请求状态，无需参考答案 |

### 1.4 方法来源


## 2. 问题定义与优化目标

### 2.1 符号定义

令 `T` 为从生成开始到首次自然 EOS 的总输出长度，包含 EOS 本身。初始预测器给每道题一条累计分布曲线 `F(t) = P(T ≤ t | Prompt, Query)`。以下公式省略题目下标，每道题都使用自己的曲线。

| 记号 | 在一次决策中的含义 | 代码中的来源 |
|---|---|---|
| `a` | 该题已消费的推理 Token 数 | `query.consumed` |
| `C` | 该题推理硬上限 | `query.hard_cap` |
| `U` | 当前池中未分配的推理额度，不含其他请求已持有的额度 | `snapshot.unallocated` |
| `L = min(C − a, U)` | 本次计算这道题的优先级时，最多可以向前看多少 Token | `limit` |
| `W` | 预测的分箱宽度，默认 16 | `interval` |
| `Q` | 每次授权的时间片上限，默认 16 | `quantum` |
| `h` | 假设从现在起最多再给该题的 Token 数 | `completion_curve` 的键 |
| `N, B` | 批内题数、该批初始推理总预算 | 实际批大小 × 每题平均预算得到 `B` |
| `H` | 预测器训练时覆盖的最大推理长度 | 本例为 256 |
| `K` | 策略允许同时持有额度或在途 Token 的请求数上限 | `capacity` |

### 2.2 优化目标

令策略 $\pi$ 下第 $i$ 题实际消耗的推理长度为 $S_i^\pi$，首次自然结束的长度为 $T_i$。自然结束指生成 EOS，长度包含该 Token。希望选择策略使下式尽可能大。

$$
\max_\pi\ \mathbb E_\pi\left[\sum_{i=1}^N
\mathbf 1\{T_i\le S_i^\pi\}\right],
\qquad \sum_i S_i^\pi\le B,\quad 0\le S_i^\pi\le C_i .
$$

达到上限时恰好生成 EOS 计为完成。达到上限仍未生成 EOS 计为截断。自然结束的答案可能错误或格式不合规，截断后也可能通过补答得到正确答案。正确率需要另行评分。

### 2.3 预算约束

例如每批 32 题，平均推理预算从 128 改为 192 时，`B` 从 4,096 改为 6,144，`C` 仍为 256。两次都使用同一个完成时间预测器。

每题另留 16 Token 用于一次受约束补答，32 题共留 512 Token。推理阶段的优先级只使用推理池的可用余额 `U`。已发给别题的额度暂时不能重复使用。预算约束针对实际消耗，回收后再次发放的额度不能重复计为成本。

#### 预测窗口与调度时间片

预测窗口决定完成时间分布的分辨率。上限为 256 时，16 个区间分别覆盖 1～16、17～32、…、241～256，另保留一类表示截至 256 仍未自然结束。恰在第 256 个 Token 自然 EOS 属于最后一个完成区间。

`quantum` 只限制单次授权量。即使时间片为 8 或 32，预测分箱仍保持 16。可用余额、单题上限和提前 EOS 都可能使实际消耗更少。时间片为 8 时，第一片结束仍可评估继续到第 16 个 Token 的收益，但模型没有单独学习前 8 个 Token 的完成概率。现有基线在区间右端点更新累计概率，非整窗的估计属于近似。

## 3. 预算分配算法

### 3.1 决策输入与候选筛选

[候选筛选](../../src/vbl_policies/common/scheduling.py)只保留仍开放、已发额度用尽、没有在途 Token、尚未达到单题上限且未被策略挂起的请求。已有余额或在途 Token 的请求各占一个槽位。空槽数为 `max(0, capacity − 已占槽位数)`，默认 `capacity=32`。没有候选、空槽或可用余额时，本次不发放额度。

### 3.2 从预测分布计算优先级

#### 第一步　计算追加推理的条件完成概率

已生成 `a` 个 Token 仍未结束，说明实际长度满足 `T > a`。在这个条件下，追加最多 `h` 个 Token 能完成的概率是

$$
P_a(h)=P(a<T\le a+h\mid T>a)
       =\frac{F(a+h)-F(a)}{1-F(a)}.
$$

分子只保留落在新增长度区间内的概率质量，分母排除此前已经结束的路径。例如 `F(16)=0.20`、`F(32)=0.80`，观察到生成 16 个 Token 后仍未结束，继续 16 个 Token 的完成概率就是 `(0.80−0.20)/(1−0.20)=0.75`。

[`completion_curve()`](../../src/vbl_policies/common/optimization.py) 只在可达的预测端点上计算这个量。候选追加长度为 `h = kW − a`，要求 `0 < h ≤ L`。同时保留起点 `Pₐ(0)=0`。非整窗位置用最近已到达的端点近似，即 `F(a) ≈ F(⌊a/W⌋W)`，且 `F(0)=0`。例如 `a=8, W=16, L=30`，可比较的追加长度是 8 和 24，分别到达总长度 16 和 32。若 `1−F(a) < 10⁻⁸`，代码跳过不稳定的除法，该题本次主分数为 0。

#### 第二步　估计实际会消耗多少 Token

假设允许再生成最多 `h` 个 Token，提前 EOS 就会停止。把还需生成的长度记为 `T−a`，条件期望消耗为

$$
D_a(h)=\mathbb E[\min(T-a,h)\mid T>a]
      =\sum_{u=0}^{h-1}\bigl(1-P_a(u)\bigr).
$$

第一个新增 Token 一定消耗。第 `u+1` 个 Token 只有在前 `u` 个 Token 仍未完成时才消耗。因此，直接用 `h` 作分母会忽略提前结束带来的节省。

实现用区间右端点近似 EOS 时间。设 `0=h₀<h₁<…<hₘ` 是上一步得到的追加长度。令 `Dₐ(0)=0`，按从短到长的顺序累加

$$
D_a(h_j)=D_a(h_{j-1})+(h_j-h_{j-1})\bigl[1-P_a(h_{j-1})\bigr].
$$

例如允许追加 32 Token，预测前 16 内完成的概率为 0.20。第一段按完整 16 计，第二段只有 80% 的路径会进入，因此预计成本为 `16 + 16 × 0.80 = 28.8`。模型不知道第一段内具体在哪个 Token 结束，估计会把这部分结束时间推到段末。VBL 账本仍按实际生成量扣费。

#### 第三步　比较单位期望成本的完成收益

对一个请求的每个可行长度，计算预计完成题数与预计新增推理消耗之比。由于一条请求至多完成一题，其预计完成题数就是完成概率。取所有长度中最大的比值作为主分数

$$
I(a)=\max_{j=1,\ldots,m}\frac{P_a(h_j)}{D_a(h_j)}.
$$

比值的单位是预计自然完成题数／推理 Token。分数越高，表示这道题存在一个单位成本下更有希望完成的追加长度。先在**同一道题内**找最高比值，再在**不同题之间**比较各自的最高值。没有可达端点时取 0。这个局部贪心选择不保证整批全局最优。

### 3.3 排序与授权

[`index()`](../../src/vbl_policies/greedy_finish/priority.py) 返回 `(best, short)`。`best` 是上式的主分数，`short = Dₐ(min(Q,L))` 是给一个时间片的预计成本。若时间片在两个预测端点之间结束，最后一小段用上一端点的未完成概率乘以该段长度。`short` 只用于同分比较。

| 顺序 | 比较项 | 谁优先 |
|---:|---|---|
| 1 | `best` | 最大比值更高的题 |
| 2 | `short` | 主分数相同时，一个时间片预计消耗更少的题 |
| 3 | `consumed` | 前两项相同时，已消耗推理 Token 更少的题 |
| 4 | 注册顺序 | 前三项都相同时，先注册的题 |

例如两题都从 0 开始，可向前看 32，`W=16`、`Q=32`。甲的 `F(16), F(32)` 为 `0.50, 0.75`，乙为 `0.25, 0.875`。甲的最高比值为 `0.75/24=0.03125`，乙为 `0.875/28=0.03125`。两者同分，甲的 `short=24` 小于乙的 28，甲优先。若采用默认 `Q=W=16`，且两题都在整窗边界、余额可覆盖一片，则两者的 `short` 都是 16，同分时就需要比较已消耗量。

如果全部候选的主分数都为 0，则按最近一次成功授权的先后轮转。未获过授权的请求最先，随后优先给最久没有获授权的请求，同序时保留注册顺序。只要有一个正分，所有候选都按上表排序，低分或零分请求仍可能排到剩余槽位。

所有候选先用同一份快照计算分数。按排序依次发放额度，每选一题占一个空槽，把本轮尚可分配的额度记为 `U_left`，初值为 `U`。

$$
g_i=\min(Q,\ U_{\mathrm{left}},\ C_i-a_i),\qquad
U_{\mathrm{left}}\leftarrow U_{\mathrm{left}}-g_i.
$$

额度或槽位用完即停止这一轮。优先级最高的跨度只用于评分，`grants()` 按上式决定授权量。哪怕最高比值出现在追加 64 的位置，`Q=16` 时本次也至多给 16。反过来，若 `Q=32` 而最高比值出现在 16，本次也可能给 32。余额不足一个时间片时可以发放尾额。

请求提前 EOS 时，已发但未使用的额度回池。后续决策使用新快照重算优先级，无需等待整批都消耗完，也无需再次调用预测网络。若槽位和预算足以让所有候选各拿一片，排序对这一轮的发放量没有影响。推理结束后，Workflow 对缺少有效答案的题按正式配置最多补答一次，每题另预留 16 Token。

### 3.4 算法伪代码

```text
每批开始
    按请求 ID 保存 Predictor 给出的每题 CDF
每次收到决策请求
    从已执行的授权事件更新轮转顺序
    读取预算快照，计算候选集合、空槽数和未分配额度 U
    若无候选、空槽或额度，返回空操作
    对每道候选题 i
        L ← min(Cᵢ − aᵢ, U)
        用初始 CDF 和已消耗量 aᵢ 构建到 L 为止的条件完成曲线
        (bestᵢ, shortᵢ) ← 最大完成收益比和一个时间片的期望成本
    若所有 best 均为零，按轮转顺序排列
    否则按 (−best, short, 已消耗量, 注册顺序) 升序排列
    依次为每个空槽挑选一个请求
        g ← min(Q, 尚未安排的余额, 该题剩余上限)
        将 Grant(i, g) 加入计划，扣减本轮待安排余额
        余额用尽时停止
    返回计划，由 Runner 提交给 VBL
```

### 3.5 边界情况

| 情形 | 本轮行为 |
|---|---|
| 余额不足一个时间片 | 可以发放尾额。没有可达端点时主分数为零 |
| 未完成概率小于 `1e-8` | 避免不稳定的除法，该题主分数为零 |
| 所有分数均为零 | 退回轮转，继续使用剩余预算 |
| 槽位不足 | 本轮未入选的请求继续等待，下轮可以重新竞争 |
| 提前 EOS 或达到上限 | 退出后续分配，未消费额度由运行时回收 |
| 额度暂时为零 | 本轮不再发放。仍有请求持有额度时，它们可继续执行并返还余额 |

GreedyFinish 只提交 `Grant`。低分不会触发主动终止。运行结束和缺失答案的处理由 Runner 与 Workflow 负责。

### 3.6 计算复杂度与额外开销

设一次决策有 $M$ 道候选题，每题至多有 $J=H/W$ 个可达端点。扫描快照为 $O(N)$。当前 `index()` 对每条曲线的端点排序，按一般排序上界，评分和跨题排序合计为 $O(MJ\log(J+1)+M\log(M+1))$。实际端点按递增顺序构造，当前每题最多 16 个。保存预测曲线占 $O(NJ)$，逐题评分和排名额外占 $O(M+J)$，另需读取本轮增量事件。

以上不含模型前向。每批由生成模型完成初始 Prefill，策略对最后一个有效位置的向量运行一次预测头。观测与预测分别计时。无论后面续额多少次，均复用这批曲线。

## 4. Predictor 设计

### 4.1 预测目标

Predictor 学习的是**给定一道题，自然 EOS 第一次出现在哪个长度区间**。同一道题在不同随机种子下可能有不同的完成长度。保留整条分布，Policy 才能分别估计“再给 16 能否完成”和“再给 32 能否完成”，并在题目仍未结束时更新估计。

### 4.2 输入特征

**在线推断。** 注册整批请求后，Runner 在第一次授权前通过 `observations(context)` 请求每题长度 0 的状态。vLLM 的同一个 Qwen2.5-1.5B-Instruct 完成 Prefill，返回最终归一化后、词表投影前的 BF16 向量，形状为 `[题数, 1536]`。第 `i` 题输入长度为 `ℓᵢ` 时，向量对应位置 `ℓᵢ−1`。例如长度 87 和 144 的两题分别取 86 和 143。后端保存待采样状态，获得额度才采样第一个输出。

**离线训练。** [PromptEncoder](../../src/vbl_policies/greedy_finish/training/encoder.py) 使用相同模型与输入 IDs，通过 [last_hidden](../../src/vbl_policies/common/hidden.py) 在因果前向中按有效长度选取末位，排除右侧 padding。两条路径都遵守 `post_norm_last_valid_bf16_v1`，不同引擎的浮点计算可能改变曲线。

训练时每题缓存一份 BF16 向量，缓存键包含提取位置版本、模型与分词器摘要、实验协议和实际输入 IDs。拟合时转为 FP32。主干保持 `eval()` 并关闭梯度，只有 GreedyFinish 私有的预测头更新参数。输入不含已生成推理、标准答案、预算档位或时间片。

### 4.3 网络结构

单隐藏层 MLP 在冻结表征上学习非线性关系，最后一层同时给出所有完成区间的分数。这样可以直接约束累计概率单调递增。线性头只用于训练和离线对照，也读取相同的 Hidden States。

| 主模型中的操作 | 每批输出形状 | 作用 |
|---|---|---|
| `Linear(1536, 128)` | `[n, 128]` | 把题目向量映射到隐藏层 |
| `GELU` | `[n, 128]` | 引入非线性 |
| `Dropout(0.1)` | `[n, 128]` | 仅训练时随机屏蔽部分激活 |
| `Linear(128, 17)` | `[n, 17]` | 每个互斥结果一个未归一化分数（logit） |
| `Softmax` | `[n, 17]` | 在每题的全部 17 类上归一化 |
| 前 16 类按长度累加 | `[n, 16]` | 得到 `F(16), F(32), …, F(256)`，供 Policy 使用 |

主模型有 `(1536 + 1) × 128 + (128 + 1) × 17 = 198,929` 个可训练参数，包含偏置。线性对照只使用 `Linear(1536, 17)`，共 26,129 个参数。两种头各自训练，使用相同的本方法输入和标签，以便判断隐藏层的贡献。

### 4.4 输出定义

设第 `k` 类的 logit 为 `zₖ`。第 1～16 类分别表示首次 EOS 落在 `1～16, 17～32, …, 241～256`，第 17 类表示到 256 仍未结束。[`forecast()`](../../src/vbl_policies/greedy_finish/predictor/model.py) 先计算各类概率，再计算累计概率。

$$
p_k=\frac{\exp(z_k)}{\sum_{j=1}^{17}\exp(z_j)},\qquad
F(16m)=\sum_{k=1}^{m}p_k,\quad 1\le m\le16.
$$

因此 `F(256)=1−p₁₇`。若先去掉第 17 类再做 Softmax，就会强制所有题都在 256 内完成，高估长窗口收益。以第 6 章的 B 题为例，若前三类概率为 `0.20、0.60、0.05`，累加后恰好得到算例用到的 `0.20、0.80、0.85`。`0.60` 是从开局看落在第二个区间的概率，`0.75` 才是已生成 16 且仍未完成后，下一窗能完成的条件概率。

### 4.5 与 Policy 的交互

[`Factory.prepare()`](../../src/vbl_policies/greedy_finish/factory.py) 只校验批次并创建独立会话。第一次 `decide` 调用 [`batch_cdf(states, caps)`](../../src/vbl_policies/greedy_finish/predictor/inference.py)，将观测行送到 CPU 上的 FP32 预测头，按内部请求 ID 缓存完整分布。后续沿用 `GreedyFinishPolicy` 的存活条件更新、优先级和轮转回退。即使第一次计划发生提交冲突，仍可复用本批的初始分布。中途不读新的隐藏状态，`allocation` 始终为空。

## 5. Predictor 训练

### 5.1 数据划分

先按题目 ID 固定子集，再采样。验证题 ID 排序后，前 `max(1, floor(4N/7))` 道用于选模，余下用于独立回放，`N` 为验证题总数且至少为 2。同一题的全部轨迹只能属于一个子集。

| 用途 | 题数 | 每题采样次数 | 轨迹数 |
|---|---:|---:|---:|
| 训练 | 6,000 | 20 | 120,000 |
| 验证集内选模与早停 | 400 | 20 | 8,000 |
| 验证集内独立调度回放 | 300 | 20 | 6,000 |
| 合计 | 6,700 | 20 | 134,000 |

另有 64 道开发题、709 道校准题和 1,319 道测试题，均不进入上述 134,000 条采样。数据来源、处理版本、分区和文件摘要见 [GSM8K 清单](../../configs/datasets/gsm8k/v1.manifest.json)。

### 5.2 轨迹采集

默认由[公共轨迹采集器](../../src/vbl_experiments/trajectories/collector.py)使用 VBL 固定配额生成。也可在独立进程中用[原生 vLLM](../../src/vbl_experiments/trajectories/native.py)，默认并发上限 1,152、显存比例 0.45、开启前缀缓存。两个引擎各自使用独立的采集版本，批处理方式可能改变生成结果。

| 参数 | 正式采集设置 |
|---|---|
| 模型、输入 | 冻结 Qwen2.5-1.5B-Instruct，BF16，[数值任务](../../configs/tasks/numeric.json)与实际聊天模板 |
| 生成参数 | 温度 0.7，`top_p=0.95`，允许自然 EOS |
| 采样 | 根种子 1301，每题 20 个由题目及编号等信息确定的种子，每条最多 256 Token |
| 记录 | 输入与输出 Token IDs、可选文本、编号、种子、长度、EOS 和结束原因，无评分 |

每条轨迹都可以用满 256 Token，避免因批内竞争提前截断。采集期间不执行补答或评分。训练时根据保存的输入 IDs 提取每题一份特征，20 次采样只用于估计完成分布。

### 5.3 从轨迹构造软标签

[`targets()`](../../src/vbl_policies/greedy_finish/training/labels.py) 对每题单独计数，文中类别从 1 开始，代码下标从 0 开始。

- 自然 EOS 出现在第 `t` 个输出 Token 时，计入第 `⌈t/16⌉` 类。长度 16 属第 1 类，17 属第 2 类，恰在 256 结束属第 16 类。
- 生成满 256 仍未 EOS 时，计入第 17 类。这里仅知道 `T > 256`，更长的完成时间没有被观测到。
- 长度不足 256 又没有 EOS 的记录不能作为正常截断样本。采样次数不足或同题种子重复也会报错。

假设一题的 20 次采样如下，表中省略计数为 0 的类别。

| 观察结果 | 类别 | 次数 | 软标签分量 |
|---|---:|---:|---:|
| 97～112 内 EOS | 7 | 5 | 0.25 |
| 113～128 内 EOS | 8 | 10 | 0.50 |
| 第 256 个 Token 恰好 EOS | 16 | 2 | 0.10 |
| 到 256 仍未 EOS | 17 | 3 | 0.15 |

第 `k` 类的目标 `yₖ` 为对应次数除以 20。这道题在 128 内完成的经验概率是 `0.25 + 0.50 = 0.75`，在 256 内为 `0.85`。正式训练的 120,000 条轨迹由此聚合成 **6,000 对“题目向量与 17 维概率标签”**。一题在一个训练轮次中只占一行。

### 5.4 损失函数

对含 `n` 道题的训练批次，使用未加权的软标签交叉熵。`yᵢₖ` 表示第 `i` 题落入第 `k` 类的经验频率，`pᵢₖ` 为预测概率。

$$
\mathcal L=-\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{17} y_{ik}\log p_{ik}.
$$

上表那道题的损失是 `−(0.25 log p₇ + 0.50 log p₈ + 0.10 log p₁₆ + 0.15 log p₁₇)`，等价于把 20 次观测各自的负对数似然取平均。训练时直接把 logits 和软标签传给 `cross_entropy`，由损失函数内部完成对数归一化。

### 5.5 训练超参数

| 参数 | 取值 |
|---|---|
| 优化器 | AdamW，学习率 `3e-4`，权重衰减 `0.01` |
| 训练批大小 | 128 题，逐轮打乱，与生成批大小 32 分开设置 |
| 隐藏层 | 128 维，GELU，Dropout 0.1 |
| 训练轮次 | 最多 50 轮，连续 5 轮未严格改善时早停 |
| 初始化种子 | 0、1、2，MLP 和线性对照各训练三次 |
| 选模指标 | 400 道选模题的平均负对数似然（NLL），越低越好 |

### 5.6 验证与选模

[训练器](../../src/vbl_policies/greedy_finish/training/trainer.py)每轮关闭 Dropout 和梯度后计算选模 NLL。每个种子保留最低 NLL 的轮次，再在同一结构内选择最佳种子。实际选中种子、轮次和指标见本次发布的 `selection.json`。

**概率校准。** 对每个端点 `t`，令 `rᵢ(t)` 为第 `i` 道选模题在该长度以内自然结束的实测比例。`selection.json` 里的 `mean_cdf` 与 `observed_cdf` 分别记录各端点预测值与实测值的跨题平均。`brier_by_endpoint` 记录对每条轨迹的二元完成事件计算的平均平方误差。

$$
\mathrm{Brier}(t)=\frac{1}{N}\sum_{i=1}^{N}
\left[r_i(t)(1-F_i(t))^2+(1-r_i(t))F_i(t)^2\right].
$$

这里 `N` 是选模题数，`brier` 为 16 个端点分数的平均值，越低越好。Brier 只用于诊断。尤其要检查短窗口是否高估，因为主分数会选取所有跨度中最大的比值，一个被高估的短窗口就可能让题目排到前面。

**调度表现。** 锁定权重后，用预留的 300 题各 20 条轨迹回放。每轮每题取一条，所有对照使用相同的 EOS 长度与截断标记。固定预算、时间片和槽位数，比较 Fixed、RoundRobin、使用训练集总体分布的 GreedyFinish、MLP 和线性头。观察自然完成题数、实际推理消耗和每千推理 Token 完成数。再改变时间片或槽位数，检查排序在不同调度条件下的作用。

## 6. 完整计算示例

### 6.1 两道题如何竞争一个槽位

下面是用于手算的假设分布。A、B 都从 0 开始，单题上限 48，池中共有 48 Token。令 `W=Q=16`、`capacity=1`，每轮只能选一题。表中给的是从开局起到各总长度的**累计**完成概率。

| 题目 | F(16) | F(32) | F(48) |
|---|---:|---:|---:|
| A | 0.40 | 0.50 | 0.55 |
| B | 0.20 | 0.80 | 0.85 |

**第一轮。** 此时 `a=0`，条件概率等于初始累计概率。每道题分别尝试三个可达端点。

| 题目 | 追加 h | 完成概率 | 期望消耗 D | 概率 / D |
|---|---:|---:|---:|---:|
| A | 16 | 0.40 | 16 | **0.02500** |
| A | 32 | 0.50 | 16 + 16 × 0.60 = 25.6 | 0.01953 |
| A | 48 | 0.55 | 25.6 + 16 × 0.50 = 33.6 | 0.01637 |
| B | 16 | 0.20 | 16 | 0.01250 |
| B | 32 | 0.80 | 16 + 16 × 0.80 = 28.8 | **0.02778** |
| B | 48 | 0.85 | 28.8 + 16 × 0.20 = 32 | 0.02656 |

A 在下一片内更可能结束，但 B 在 32 Token 处的比值更高。两题的 `(best, short)` 分别为 `(0.02500, 16)` 和 `(0.02778, 16)`。**先给 B 16 Token**，池中剩 32。

**第二轮。** 假设 B 用完 16 仍未结束。A 仍可比较 16 和 32，主分数仍为 0.02500。B 此时已消耗 16，比较的是从当前位置继续到总长度 32 或 48 的收益。

| B 追加 h | 条件完成概率 | 期望消耗 D | 概率 / D |
|---:|---:|---:|---:|
| 16 | (0.80 − 0.20) / 0.80 = 0.75 | 16 | **0.04688** |
| 32 | (0.85 − 0.20) / 0.80 = 0.8125 | 16 + 16 × 0.25 = 20 | 0.04063 |

**再给 B 16 Token**，池中剩 16。

**第三轮。** 假设 B 到 32 仍未结束。现在只能再给一片。B 的条件完成概率为 `(0.85−0.80)/(1−0.80)=0.25`，主分数降到 `0.25/16=0.015625`。A 的主分数仍为 `0.40/16=0.025`。**本轮给 A 16 Token**。前三轮顺序是 `B → B → A`。优先级变化来自已消耗长度和池内余额，初始预测曲线始终没有改变。

### 6.2 提前完成与尾额再分配

假设 A 在第 10 个 Token 自然结束，而 B 要到第 50 个 Token 才会结束。第三轮 A 退回 6 个 Token。此时 B 已用 32，距下一个端点 48 还差 16，余额无法覆盖。唯一候选 B 的主分数为零，轮转规则仍会把 6 个 Token 给它。

| 轮次 | 决策前余额 | A 主分数 | B 主分数 | 授权 | 实际消耗 | 执行后余额 |
|---:|---:|---:|---:|---|---:|---:|
| 1 | 48 | 0.02500 | 0.02778 | B 获 16 | 16 | 32 |
| 2 | 32 | 0.02500 | 0.04688 | B 获 16 | 16 | 16 |
| 3 | 16 | 0.02500 | 0.015625 | A 获 16 | 10 | 6 |
| 4 | 6 | 已结束 | 0 | B 获 6 | 6 | 0 |

整批累计授权 54，实际消耗为 A 的 10 加 B 的 38，恰好 48。只有 A 自然完成。这个结果说明为什么预算利用率必须按实际消耗计算。

### 6.3 用真实策略复算

从项目根目录启动 `PYTHONPATH=src python3` 后运行以下代码。示例直接注入假设的 CDF，使用真实的预算账本和分配算法，Fake 只模拟生成长度。每轮打印请求、授权量、实际消耗及执行后余额。示例只有一个槽位，唯一一次轮转也只有一个候选，因此可以省略历史事件。

```python
from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyContext
from vbl_policies.greedy_finish import GreedyFinishPolicy

curves = {"A": (0.40, 0.50, 0.55), "B": (0.20, 0.80, 0.85)}
policy = GreedyFinishPolicy(curves, interval=16, quantum=16, capacity=1)
with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("batch", 48))
    for name, length in [("A", 10), ("B", 50)]:
        rt.add_query(QuerySpec(name, "batch", 48), FakeRequest(length=length))

    for name, amount in [("B", 16), ("B", 16), ("A", 16), ("B", 6)]:
        before = rt.snapshot("batch")
        plan = policy.decide(PolicyContext(before, (), {}, {}))
        assert plan.operations == (Grant(name, amount),)
        rt.apply("batch", *plan.operations)
        for _ in range(amount):
            rt.step()
            if not rt.snapshot("batch").queries[name].remaining:
                break
        after = rt.snapshot("batch")
        print(name, amount, after.consumed - before.consumed, after.unallocated)
    assert (after.queries["A"].consumed, after.queries["B"].consumed) == (10, 38)
    assert after.consumed == 48 and after.unallocated == 0
```

## 7. 代码结构与使用方法

### 7.1 代码职责

下列文件位于 [`src/vbl_policies/greedy_finish/`](../../src/vbl_policies/greedy_finish/)。

| 入口 | 负责的工作 |
|---|---|
| [config.py](../../src/vbl_policies/greedy_finish/config.py) 与 [factory.py](../../src/vbl_policies/greedy_finish/factory.py) | 校验调度参数，准备每批预测和策略实例 |
| [policy.py](../../src/vbl_policies/greedy_finish/policy.py) 与 [priority.py](../../src/vbl_policies/greedy_finish/priority.py) | 选择候选、计算分数、提出授权计划 |
| [protocol.py](../../src/vbl_policies/greedy_finish/protocol.py) | 定义特征版本与生成协议指纹 |
| [predictor/](../../src/vbl_policies/greedy_finish/predictor/) | 接收初始隐藏状态、定义网络、校验权重和生成 CDF |
| [training/](../../src/vbl_policies/greedy_finish/training/) | 定义采样约束、特征缓存、软标签、拟合与选模 |

### 7.2 配置入口

| 想调整的内容 | 配置文件 |
|---|---|
| 时间片、策略槽位 | [策略配置](../../configs/policies/greedy_finish.json) |
| 采集次数、上限、根种子 | [共享采集配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/collect.json) |
| 生成分布 | [共享采样参数](../../configs/sampling/reasoning.json) |
| 预测窗口、使用条数及上限、网络、优化器 | [预测器配置](../../configs/predictors/greedy_finish/qwen2.5-1.5b-instruct.json) |
| 单题推理上限、采样、补答 | [工作流配置](../../configs/workflows/reasoning.json) |
| 数据集、模型、批大小、平均预算、推理种子 | [公共实验配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/base.json) |
| 训练及对照方法与权重版本 | [方法实验目录](../../experiments/gsm8k/qwen2.5-1.5b-instruct/greedy_finish/) |

### 7.3 运行与接入

线上要求[补丁版 vLLM V1 的单模型观测能力](../guides/backend.md#5-在同一请求上读取隐藏状态)。实验入口自动核对基础模型指纹。Python 接入将原来的 `encoder=...` 改为 `model_sha256=...`，传入实际生成模型的文件摘要。推断时只加载本方法的预测头，`training/encoder.py` 仅供离线提取与对照。首轮观测缺失、行顺序或位置异常、宽度或精度不匹配时直接报错。

#### 小规模复现

第 6 章无需 GPU 或权重。以下真实模型命令从项目根执行，环境和资源位置见[实验指南](../guides/experiments.md)。已有正式 study-1 权重时，直接从预检开始。

```bash
py=.venv/bin/python
x=experiments/gsm8k/qwen2.5-1.5b-instruct
gf="$x/greedy_finish"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=.deps/vllm:src
"$py" scripts/run.py --config "$gf/run.json" --formal --check
```

预检检查数据、基础模型、协议和权重，不初始化生成引擎。默认配置应列出 GreedyFinish、RoundRobin、Fixed 三种方法，1,319 题、42 批、18 个运行单元。下面两条命令分别启动小规模验证和全量对照，需可用 GPU。使用未占用的输出目录。

```bash
trial=$(mktemp -d /tmp/vbl-trial.XXXXXXXX) || exit 1
"$py" scripts/run.py --config "$gf/run.json" --limit 39 --record-level decision \
  --output "$trial/greedy-finish-39"
"$py" scripts/run.py --config "$gf/run.json" --formal --record-level decision \
  --output results/experiments/greedy-finish-full
```

小规模验证取首个种子，39 题分成 32 和 7 两批。两档预算、三种方法共 6 个单元、234 条评分，其中 GreedyFinish 做 4 次批预测。全量对照使用三个种子，输出包含逐题预测、预算、决策和评分。

#### 从头采集与训练

先执行上面的环境设置。六种方法只需采集一次，已有兼容的 `raw-v1` 时直接执行训练命令。原生采集的环境和独立版本设置见[使用指南](../guides/shared-trajectories.md)。已有同名版本时选择新的版本号，并在自己的运行配置中同步设置 `predictor_version`。

```bash
# 公共版本只采集一次，已有匹配版本时跳过下一行
"$py" scripts/collect.py --config "$x/collect.json" --engine vbl --version raw-v1
"$py" scripts/train.py --config "$gf/train.json" --version study-1
```

正式训练默认从 `raw-v1` 读取，权重位于 `artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/greedy_finish/study-1/`。用 `--source-version` 改变输入版本，`--version` 指定新权重版本。[小样本试训和回放](../guides/shared-trajectories.md)使用项目外目录，试训权重仅限开发分区。

#### Python 接入

```python
from pathlib import Path
from vbl_experiments.manifest import fingerprint, model_files
from vbl_policies import build_factory

model = Path("models/llm/Qwen2.5-1.5B-Instruct")
path = Path("artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/greedy_finish/study-1")
factory = build_factory(
    "greedy_finish", checkpoint=path / "predictor.json",
    model_sha256=fingerprint(model_files(model)),
    quantum=16, capacity=32,
)
```

将 `factory` 作为 `reasoning_policy_factory` 传给 `ReasoningWorkflow`。直接接入时，调用方负责使用与训练一致的模板与采样设置。通过实验入口时会自动检查生成协议。

### 7.4 权重兼容性

#### 跨预算复用

把 `C` 降到 128 时可以复用同一份覆盖到 256 的权重。设 `F(t)` 为在 `t` 个推理 Token 内自然完成的概率。已经生成 `a` 个 Token 时，只评估满足 `a + h ≤ C` 且不超过池内可用额的追加长度 `h`。缩小上限时保留未完成概率 `1 − F(C)`。例如 `F(128) = 0.4` 时，128 内完成的预测概率仍为 40%。`C > H` 会在预检时被拒绝。

| 变化 | 如何处理 |
|---|---|
| 平均预算、时间片或槽位改变 | 复用权重。检查调度效果，尤其是时间片小于预测窗口时 |
| 更换模型或分词器，改变特征位置或预测分箱 | 为新组合准备匹配的预测器，不能仅凭向量维度相同复用 |
| 任务配置、推理采样、模型精度或后端改变 | [协议指纹](../../src/vbl_policies/greedy_finish/protocol.py)变化，实验预检会拒绝不匹配的权重 |
| 仅调整补答策略 | 保持任务和推理协议不变时可复用。最终正确率需要重新评估 |
| 更换数据集 | 按新数据集和模型 ID 选择版本，核对训练来源，在新分布上验证校准和调度效果 |

## 8. 实验验证与局限性

### 8.1 验证方法

先运行本方法的单元测试，再用独立开发集检查边界和预算守恒。

### 8.2 结果记录

按[实验指南](../guides/experiments.md)使用本次新生成的完整矩阵，分别报告准确率、直接正确、补答和实耗。

### 8.3 适用条件与局限

- **对预测误差敏感。** 取最大比值可能放大某个窗口的高估。分箱也会丢失窗口内部的完成时间，无法从初始曲线看出推理中途改变了解题思路。
- **排序需要竞争才有作用。** 若余额和空槽足够给每题发一片，排序不会改变本轮分配。比较不同策略时应同时记录槽位、批大小和时间片。
