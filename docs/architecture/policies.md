# v03 动态预算分配策略架构设计

[方法目录](../policies/README.md) · [项目架构](overview.md) · [Task 与 Workflow](task-workflow.md) · [算法开发与公平对比规范](../guides/algorithm-development.md)

**设计目标**是在相同任务、推理总额和补答规则下替换策略，让每种方法独立选择如何预测、如何规划、何时续额。预算由 VBL 唯一记账。每批独立决策，批间不转移余额。

三个初始预测方法、LiveFinish、[LiveCorrect](../policies/live_correct.md) 和 [LiveGain](../policies/live_gain.md) 均从生成后端读取 Hidden State。[方案 D](single-model-hidden-state.md)提供通用后端观测和控制能力。八种方法已通过 [工厂](../../src/vbl_policies/registry.py) 接入 [同步 Runner](../../src/vbl/control/runner.py)。使用步骤见[操作指南](../guides/policy.md)。

## 1. 系统边界

```mermaid
flowchart TB
    Data["Dataset Adapter"] -->|TaskInput| Task["Task 与模型适配器"]
    Data -->|Reference| Eval["离线 Evaluator"]
    Task -->|精确 Prompt IDs| WF["Workflow 与预算拆分"]
    Exp["实验配置与方法选择"] --> WF
    Exp --> F["所选方法的工厂"]
    Train["共同原始训练题集"] --> Own["该方法独立训练、验证和保存"]
    Own -->|仅本方法的权重| F
    WF -->|无标签批次| F
    F -->|本批策略及可选固定配额| R["推理 Runner 与 Policy"]
    WF -->|推理池| R
    R <-->|计划与事件| V["VBL Runtime 与后端"]
    R -->|整批推理终止| A["Answer Contract 与 Finalizer"]
    WF -->|独立补答池| A
    A <-->|Fixed 与独立请求| V
    A --> Out["预测归档"]
    Out --> Eval
```

| 层 | 拥有的职责 | 对外边界 |
|---|---|---|
| 实验装配 | 选择方法、数据、模型、预算和种子，创建并释放本次运行的资源 | 公共设置与方法配置分开保存。训练和评测分开调用 |
| Dataset、Task、Model Adapter | 输入映射、任务提示、模板、精确 Token IDs、答案契约 | 参考答案走独立评估路径。Policy 无需理解 GSM8K 字段 |
| Workflow | 预算预留、请求准入、样本与 Query 映射、推理和补答、归档 | 只区分预定配额与在线决策，由工厂提供本批策略 |
| 单个 Policy | 私有训练和推断、价值计算、分配算法、调度历史与停止规则 | 读 `PolicyContext`，返回 `PolicyDecision`。可复用无状态算法 |
| Runner、VBL、后端 | 收集快照与事件、原子提交、逐 Token 计费、保留及释放请求状态 | 维持单一账本，核心不导入具体策略、训练框架或评分代码 |
| Evaluator | 关联参考值、判分、计算质量指标 | 策略运行期间不提供测试标签、对错信息或未来输出 |

## 2. 八种方法的决策语义

设当前池可用余额为 `U = snapshot.unallocated`，题目已生成 `a` 个 Token，推理硬上限为 `C`。`h` 表示从当前状态再考虑的预算，`q` 为单次最多授权的时间片，`K` 为同时持有额度或在途 Token 的请求上限。本文中 `K` 仅表示调度并发，补答上限另记为 `A`。

| 方法 | 预测时机 | 分配方式 | 真实授权 |
|---|---|---|---|
| Fixed | 无 | 按题指定或按注册顺序均分 | 初始一次，余额回池后不再发放 |
| RoundRobin | 无 | 未获服务者优先，再按最早获授权者轮转 | 有空位时续发时间片 |
| GreedyFinish | 初始 Hidden State | 按单位期望消耗带来的条件完成概率排序 | 事件触发，短时间片 |
| KnapsackFinish | 初始 Hidden State | 多选背包最大化预计自然完成数量 | 生成前一次确定配额，无续额 |
| GreedyGain | 初始 Hidden State | 跨窗口选取单位 Token 最大正净收益 | 生成前一次确定逐题配额 |
| LiveFinish | 每轮最新前缀 | 最大化预期自然结束数 | 等本轮授权耗尽后重算，短时间片 |
| LiveCorrect | 每轮最新前缀 | 最大化预期自然结束且答对的题数 | 滚动背包，默认 K=8、Q=16 |
| LiveGain | 每轮最新前缀 | 最大化相对立即作答的最终答对概率增量 | 滚动背包，默认 K=8、Q=16，允许主动停推 |

### 2.1 从初始预测更新决策

**GreedyFinish** 可以预测总完成长度的分布 `F(t) = P(T ≤ t)`。已生成 `a` 个 Token 仍未结束时，继续推理最多 `h` 个 Token 的完成概率为 `p(h) = [F(a+h) − F(a)] / [1 − F(a)]`。期望消耗为 `c(h) = Σₖ [1 − F(a+k)] / [1 − F(a)]`，求和范围为 `k = 0 … h−1`。按可行范围内最大的 `p(h) / c(h)` 排序。剩余概率接近零时避免除零，并记录该题缺少可靠区分度。

**KnapsackFinish** 的独立预测器从初始 Hidden States 预测各长度的自然完成概率。开局按总额求解一次多选背包，由 `DeferredFixed` 在计划成功后绑定完整配额。零配额题已参与观测，明确终止且不生成推理 Token，提前结束回收的余额留在池内。详见[方法说明](../policies/knapsack_finish.md)。

**GreedyGain** 从初始 Hidden State 预测各端点的最终答对概率。每题先分一个窗口，再枚举余额内的所有目标端点，按 `[S(c) − S(b)] / (c − b)` 选择最高正收益并一次追加整个跨度。注册前校验首窗，注册后经 `DeferredFixed` 提交完整配额表。详见[方法说明](../policies/greedy_gain.md)。

### 2.2 在线预测的三种目标

记 `s` 为当前精确提示和已提交的推理前缀。三种方法独立训练。每轮预测时，未来长度以当前前缀为起点，避免重复按已消耗长度做条件化。

| 方法 | 未来 `h` 个 Token 的价值 | 训练时如何构造监督 |
|---|---|---|
| LiveFinish | 给定 `s`，在该范围内自然结束的概率 | 由各窗条件结束概率计算累计完成曲线。自然 EOS 为事件，到达上限仍未 EOS 为右删失 |
| LiveCorrect | 给定 `s`，在该范围内自然结束且自然答案判对的联合概率 | 用自然输出、任务契约和评分器区分正确完成、其他自然结束和继续生成。没有自然有效答案的 EOS 不记为正确完成 |
| LiveGain | `V(s,h) − V(s,0)`，其中 `V` 是按完整 Workflow 最终答对的概率 | 对训练前缀分别模拟立即停止和继续若干步后停止，按实际契约选择直接答案或补答，再离线评分 |

例如，题目甲的立即作答成功率为 85%，多给 32 Token 后为 88%。题目乙从 30% 提升至 65%。只能给一题追加 32 Token 时，LiveGain 选择乙，预测增益为 35 个百分点。这里的数值仅用于解释目标。线上用本方法的预测值做决策，不能实际试答多个分支再挑结果。


## 3. 策略装配与生命周期

[批次装配](../../src/vbl_policies/preparation.py)与[决策协议](../../src/vbl/control/policy.py)分别负责注册前准备与注册后的决策。策略可只实现 `decide(context)`，也可按需增加观测声明。

| 接口 | 生命周期 | 内容 |
|---|---|---|
| `PolicyFactory` | 单次方法运行 | 持有本方法配置和可选冻结预测器。创建本批的 `PreparedPolicy`，运行结束释放资源 |
| `PolicyBatch` | 一次推理批次 | 只读有序成员，每题含稳定样本键、内部 Query ID、硬上限及按需提供的 Prompt IDs。另含池总额和实际上下文上限 |
| `PreparedPolicy` | 一个池 | 本批 `Policy`、稳定方法标识、是否追踪前缀，以及可选的确定配额映射。按内部 Query ID 执行 |
| `PolicyContext` | 同一快照边界 | `snapshot`、增量 `events`、可选 `prefixes`、无标签 `query_data`、`last_result` 与可选临时视图 `features` |
| `PolicyDecision` | 一次决策 | 预算操作、诊断与可选 `expected_consumed`。Runner 负责控制版本和计划 ID |

1. **先准备后提交。** Workflow 先拆分预算，用现有 Model Adapter 渲染并检查上下文，再一次性生成内部 ID 映射。工厂只收到经过筛选的无标签字段。用户显式配额仍按样本 ID 传入，装配时转为内部键。并列按稳定批内位置裁决，避免 UUID 影响结果。
2. **区分三种零额度。** 注册前已知零配额时用 `skip_query`。延后确定的 `DeferredFixed` 先注册并读取初始向量，首个计划生效后固定完整映射，零配额请求终止，可能已经做过 Prefill。在线轮次中暂时未获分配的请求可继续等待。完整配额必须逐题落在 `[0,C]` 内且总和不超过推理池预算。
3. **每批独立。** RR 队列、预测输入、规划轮次和诊断只属于本池。批后关闭订阅、释放池及临时张量。即使请求注册、预测或求解中途失败，也保留调用方的 Runtime 供下一批使用。同方法在多个批次间仅复用冻结权重和明确允许的只读资源。
4. **按需取前缀。** 三个初始预测方法只在首轮申请长度 0 的向量。三种 Live 方法在轮次边界声明 `FeatureRequest`，逐行校验已提交长度和位置，读取临时 `features`，只缓存数值预测结果。LiveGain 在策略内校验端点概率并减去当前停止概率，LiveFinish 与 LiveCorrect 保留累计概率校验。观测错位或预测异常立即中止。
5. **选择装配入口。** 支持 `reasoning_policy=` 裸策略和默认固定分配。也可选择 `reasoning_policy_factory=`，同一次调用最多指定一种。裸策略由用户管理状态。内置方法的批间隔离由工厂负责。补答阶段始终独立使用 Fixed，无需启动推理预测器。

### 3.1 对现有代码的影响

| 现有位置 | 调整内容 |
|---|---|
| [Workflow](../../src/vbl_workflows/workflow.py)、[StageExecutor](../../src/vbl_workflows/execution.py) | 移除两处重复的 Fixed 配额推导。拆开渲染、装配和请求提交，使固定配额只计算一次 |
| [控制协议](../../src/vbl/control/policy.py)、[ContextBuilder](../../src/vbl/control/context.py) | 复用现有只读协议与增量前缀。新增的批次输入只包含明确列出的必要字段 |
| [Runner](../../src/vbl/control/runner.py) | 保持同步推进和冲突处理。用 `observations` 申请特征，用 `on_diagnostics` 汇总策略报告，含空决策和冲突尝试。原有 `observe` 回调仍接收增量事件 |
| [Finalizer](../../src/vbl_workflows/finalizer.py) | 保留通用默认行为，动态实验配置显式处理主动停止后的补答 |
| [阶段结果](../../src/vbl_workflows/results.py)、[归档](../../src/vbl_workflows/artifacts.py) | 保留预定 `allocation` 的原义。动态分配使用空值，另记实际授权、消耗和归还。逐批状态与稳定的运行配置分开保存 |
| [全量入口](../../scripts/run.py) | 各方法统一使用 run.py。跨方法汇总单独提供 |

## 4. 调度、求解与执行

### 4.1 一个调度周期

1. **观察。** 先从 `plan_applied` 更新已提交的服务顺序。候选为 `OPEN`、无剩余额度、无在途 Token、未被 Hold、尚未达到硬上限的请求。等待预算的请求正是续额候选，不能用表示“已可执行”的 `eligible` 筛掉它们。
2. **触发。** 事件调度在初始化、进入预算等待、请求终止等决策点检查空位。轮次调度要求上一轮所有授权都已用尽或归还，且无在途 Token。Runner 由于周期或计划事件再次调用时，未满足条件就跳过昂贵的预测。
3. **规划。** 当前可用槽位为 `max(0, K − 已持有额度或在途 Token 的请求数)`，每条请求只计一次。`K` 限制实际授权并发。已注册的等待请求仍占后端驻留容量，须按整批做准入检查。
4. **授权。** Live 方法对选中的候选逐个发放 `min(q, h, U, C−a)`。RoundRobin 和 GreedyFinish 使用 `min(q, U, C−a)`，GreedyFinish 评分所用的未来长度仅供排序。每次都从本次计划的可用额中扣去刚发出的数。固定配额执行已确定的额度。所有命令通过同一原子计划提交。
5. **确认。** 基于前缀的计划携带所有参与规划请求的 `expected_consumed`。冲突后重新读取观察并重新规划，服务队列和已执行轮次只随成功回执推进。失败尝试的耗时仍计入真实成本。预测和求解均在账本锁外执行。

池始终满足 `总额 = 已消耗 + 在途 + 各请求剩余额度之和 + 未分配`。只有最后一项可用于新的 Grant。EOS 自动归还未用额度。时间片结束进入等待，后续授权沿用原请求、KV 和采样状态。首版依靠短时间片和终态回收即可。

### 4.2 优化器与时间粒度

KnapsackFinish、LiveFinish、LiveCorrect、LiveGain 可以共用**纯多选背包求解函数**。每题提供一组 `(h, value)`，恰选一个选项，最大化价值之和，约束 `Σh ≤ U`。每组含 `(0,0)`，且 `0 ≤ h ≤ C−a`。该输入只约束求解器，方法内部的预测形式自由。支持非单调收益。相同总价值优先选择较小总成本，再按稳定批内顺序裁决。小规模用穷举核对最优值。

KnapsackFinish 直接使用背包结果作为最终配额，无时间片或策略槽位参数。对 Live 方法，背包输出表示当轮规划。`K` 仅限制本轮真正发放的请求数，按选中项价值降序、长度升序、批内位置升序选取。这样得到的执行序列不保证跨轮全局最优。每次重新规划均以新的真实余额为准。

调度时间片、预测器区间、规划候选长度分别配置。例如每次只发 16 Token 的策略可以规划未来 64 Token。只有 64 Token 分箱的预测器不能直接把整箱概率赋给 16 Token。各方法声明支持范围、取值规则和越界处理。正式配置预检拒绝无法解释的网格。

### 4.3 停止规则

| 情形 | 预期处理 |
|---|---|
| 余额已分配但尚未消费完 | 允许现有请求继续执行。`U=0` 单独不足以判定整池耗尽 |
| 尚有请求在执行，其他请求本轮未选中 | 继续等待决策点，保留未选中请求 |
| RR、GreedyFinish 只剩少量余额或有效预测全零 | 允许最后一个短片，GreedyFinish 无正分时退回轮转 |
| KnapsackFinish 没有正收益可行选项 | 分配零额度，剩余预算不再发放 |
| Live 方法在一轮结束后没有正价值的可行选项 | 对可决策的剩余请求发出 `Finish(Reason.POLICY)`。区分无正收益与剩余额度小于最小可估范围，记录未用额度 |
| 预测结果缺失、非有限、错配或推断失败 | 标记失败并清理，禁止用零分或其他方法权重掩盖错误 |
| 整池实际耗尽 | 交由 Runner 以 `Reason.POOL_BUDGET` 结束剩余请求 |
| 外部 Hold 导致完全无法推进 | 手动 Runner 返回 `WAITING_FOR_CONTROL`。同步 Workflow 以 `NoProgress` 退出并清理，不能误入补答 |

## 5. 预测器归属与训练数据

**六个预测方法，六套独立训练产物。** Fixed 和 RoundRobin 不引入训练依赖。GreedyFinish、KnapsackFinish、GreedyGain、LiveFinish、LiveCorrect、LiveGain 各自拥有特征、标签、模型、优化目标、训练命令、推断代码、权重和缓存。即使架构相同，也各自初始化、训练、选模和加载。没有全局 Predictor 实例或跨方法的预训练策略头。

```text
src/vbl_policies/
  fixed/                   固定配额与批量入口
  round_robin/             轮转状态与授权
  greedy_finish/           单位期望成本的完成收益排序、独立预测和训练
  knapsack_finish/         全局完成数量规划、独立预测和训练
  greedy_gain/             本方法的窗口收益与训练探针
  live_finish/             本方法的前缀完成预测
  live_correct/            本方法的自然正确完成预测
  live_gain/               本方法的立即作答与继续推理收益
  common/                  候选、求解、同步轮次和训练辅助函数
configs/policies/<method_id>.json
configs/predictors/<method_id>/<model>.json
artifacts/trajectories/<dataset>/<model>/<method_id>/<version>/
artifacts/features/<dataset>/<model>/<method_id>/<version>/    按需生成
artifacts/predictors/<dataset>/<model>/<method_id>/<version>/
docs/policies/<method_id>.md
```

以上为实现目录。按需要拆文件，简单方法无需空的预测器目录。公共工具包括 Token 编码、无状态数学函数、求解器、优化循环和归档工具。每个方法自行构造模型、样本和损失。在线装配不得从其他方法目录取训练轨迹、特征、派生标签、预测表、权重或缓存。生成用的基础模型可跨方法保持相同。

跨方法以训练与验证题集、模型和生成条件为比较基准。原始题目和参考答案按稳定键核对题集指纹。每种方法可分别选择采样条数、观察上限、预测网格、标签、结构和训练参数，实际选择与额外计算成本应记录在报告中。测试集不得参与训练、选模、调参或在线预测。

六种学习方法均已接入[共享原始轨迹](shared-raw-trajectories.md)。基础版本包含 `collection_config.json`、`manifest.json`、`train.jsonl` 和 `validation.jsonl`，增量版本只保存新增记录和父版本引用。特征和标签由方法私有的准备步骤生成。两个 Gain 方法各自准备补答和评分，回放只在选模结束后处理预留题。

新训练的预测器版本包含 `publication.json`、`training_config.json`、`selection.json` 和 `predictor.json`。初始隐藏状态方法使用 `model.schema=2`，部署时需要清单指向的独立权重。LiveFinish 使用 `model.schema="survival_v1"`，LiveCorrect 使用 `model.schema="natural_correct_v1"`，LiveGain 使用 `model.schema="prefix_gain_v1"`。三者各自另存 `head.safetensors`。LiveGain 的 `bce_only/` 仅用于离线对照。

正式实验在同一矩阵内核对各学习型方法的训练与验证题集摘要、权重归属、模型指纹与各自的生成协议。详见[实验指南](../guides/experiments.md)。

### 模型绑定与预测范围

Policy 开发者为具体基础模型定义 Predictor、特征提取、标签和训练流程。VBL 负责预算与执行控制。初始预测使用完整 Prompt 与 Query 的模型内部表示，三种 Live 方法使用与当前已提交前缀对应的状态。每个方法单独决定提取位置与训练配置。

六种预测方法均可在各自模型和预测覆盖范围内复用权重，实验只调整批次总额和单题硬上限。GSM8K 的[三种上限](../guides/add-model.md)随模型配置。运行时由用户指定平均预算。预测范围与预算的关系见 [GreedyFinish](../policies/greedy_finish.md#跨预算复用)。

## 6. 推理与补答的衔接

通用 Workflow 继续支持原有的补答模式。早期动态对照使用[独立 GSM8K 配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/main.json)。每批 `N` 题，平均推理额度 `B`，每题补答上限 `A=16`，分别预留 `N×B` 和 `N×A`。Qwen 推理硬上限为 512，DeepSeek 为 1536。任何方法均不得跨池或跨批挪用余额。

**示例**　两题共 256 个推理 Token，补答另留 32。以 `q=16, K=2` 的 RoundRobin 调度，A 在第 50 个 Token 生成 EOS，第四片的 14 个未用 Token 自动回池。若 B 一直未结束，最终最多可用 206 个 Token，最后一片为 14。相同轨迹下，Fixed 将 B 限制为 128，推理池还剩 78。即使 A 自然结束，是否进入补答仍取决于答案契约。

| 推理结果 | 正式动态实验中的处理 |
|---|---|
| 成功终止且已有合规答案 | 直接采用，不能根据对错决定是否重试 |
| EOS、达到硬上限、配额或池预算耗尽，缺少合规答案 | 使用独立补答池至多补答一次 |
| 策略主动停止或最终零推理输出，缺少合规答案 | 显式开启 `finalize_on_policy_finish=true`，允许按同一规则补答 |
| 正在等待时间片 | 仍处于推理阶段 |
| 后端错误、取消、池提前关闭 | 保留失败原因，不补答，不计为完整实验 |
| 补答格式不合法 | 记录无效并按评分规则计错，不重试 |

通用默认值仍为 `false`。新实验对所有方法显式使用相同值并记录设置指纹。新设置下的正式横向表包含同设置的 Fixed。

## 7. 可观测性与比较口径

- **每次决策**记录批次、观察事件序号、候选数、当前余额、槽位、规划额度、实际操作、回执、退化或停止原因、预测及求解耗时。两次重试可有两次计算，但只有已提交的 Grant 计入授权。空决策只保留汇总计数和必要耗时，避免写重复曲线。
- **每题**保留原始输出、首次与累计授权、实际消耗、归还、等待和续额次数、结束原因及补答来源。计划值不能替代实际消耗。零推理题仍计入最终评分分母。
- **每次运行**分开保存公共设置、方法配置、训练清单与权重摘要。质量指标含最终准确率、自然结束率、推理答案有效率、补答率及正确率。资源指标含两池消耗与利用率、每千输出 Token 答对数、补答 prefill、零推理题占比、预测开销和端到端耗时。
- **计时**区分生成前准备、运行中预测、求解、推理 Runner、补答 Runner、归档评分和总墙钟。运行中的策略时间已包含在 Runner 墙钟内。额外特征前向与训练探针的成本单列，不重复记为评测生成的输出。
- **解释**按相同公共设置比较完整方法，报告各随机种子及均值和样本标准差。独立训练后的 GreedyFinish 与 KnapsackFinish 同时改变预测器和预算规则，其差值不能单独归因于背包算法。效果提升不作为实现正确性的条件。
