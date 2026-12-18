# 基于 VBL 开发预算算法与公平对比规范

初次接触 VBL，建议先完成[从零开发一个VBL预算分配算法](first-policy.md)。

适用范围为 v03 的预算分配算法。研究问题是给定相同的输入、模型、生成规则和预算，改变分配策略后，最终答对多少题、耗费多少资源。本文规定进入同一张主结果表的条件。模型、提示词、采样或补答机制本身的研究应另设实验组。

[开发接口](policy.md) · [装配架构](../architecture/policies.md) · [单模型观测](backend.md#5-在同一请求上读取隐藏状态) · [正式实验](experiments.md) · [自动检查](../../tests/experiments/test_policy_contract.py)

## 1. 先确定允许的改动

| 范围 | 算法开发者可以做什么 | 审查边界 |
|---|---|---|
| `src/vbl_policies/<id>/` | 新增决策器、工厂、配置校验、预测头、标签、损失、私有准备与训练逻辑 | 方法内闭合，线上不能导入训练代码、评分或生成引擎 |
| `src/vbl_policies/registry.py` | 登记唯一正式 ID，接入工厂 | 只做注册和分发，不放评分、特征、调度或方法特例 |
| `configs/policies/<id>.json` | 设置本方法的 K、Q、窗口或其他公开参数 | 不覆盖公共生成参数，不修改对照方法配置 |
| `configs/predictors/<id>/<model>.json` | 定义模型绑定、训练采样、网络结构与选模参数 | 仅学习型策略需要。按方法和基础模型分别训练 |
| `experiments/<dataset>/<model>/` | 在 main.json 登记方法，按需新增 train/<id>.json，复用 collect.json | 主对照不能私自覆盖数据、批次、预算、补答、评分或生成种子 |
| `tests/policies/`、`tests/experiments/` | 增加方法单测和跨层验收 | 不删除或放宽既有断言来通过测试 |
| `docs/policies/`、`tools/policies/<id>/` | 增加说明、验收摘要、可选回放和分析 | 正式运行不得依赖工具、测试、示例、历史归档或本地路径 |
| `src/vbl_policies/common/`、`preparation.py` | 优先调用现有接口 | 修改公共语义或新增复用机制应单独审查，并回归所有受影响方法 |

**在一次算法变更中保持以下部分不变。**

- `src/vbl/`、`adapters/` 和后端补丁。不得改记账、准入、事件、授权、EOS、Runner 触发条件、观测边界、KV 或调度实现来迁就方法。
- `src/vbl_datasets/`、`src/vbl_tasks/`、`src/vbl_workflows/`、`src/vbl_evaluation/`。不得改题序、Prompt、Answer Contract、补答条件、评分容差、失败处理或分母。
- `src/vbl_experiments/`、`scripts/`、公共配置、数据清单、既有基线及其权重。不得为某个方法另开预算池、生成路径或只对它启用重试。
- 若确实缺少通用能力，先说明为什么现有接口不足，单独提交不依赖方法名的框架变更与兼容测试。冻结新框架版本，所有受影响对照在新版本上重跑。旧成绩保留来源，不能直接当作新框架下的同条件结果。

例如，LiveGain 允许负收益，处理位置是自己的 `value_row`。不能让 VBL 改变额度含义，也不能取消 LiveFinish 对累计曲线的单调性检查。

## 2. 从设计到接入

### 第一步　写出方法契约

为方法选择唯一的 snake_case ID。先写清目标事件、可观察状态、动作、成本、决策时机、停止规则、平分裁决和预期失败情况。列出需要的特征、采样次数与训练资源。对照实验明确哪些变量会变，哪些保持固定。

| 模式 | 推荐参考 | 决策边界 |
|---|---|---|
| 无模型、动态续额 | [RoundRobin](../../src/vbl_policies/round_robin/policy.py) | 从快照和已提交事件计算授权 |
| 注册前已知完整配额 | [Fixed](../../src/vbl_policies/fixed/policy.py) | 校验每题配额、总额和上限 |
| 读取初始向量后一次分配 | [KnapsackFinish](../../src/vbl_policies/knapsack_finish/policy.py) | `DeferredFixed` 在提交成功后确认完整配额 |
| 初始预测、按账本动态续额 | [GreedyFinish](../policies/greedy_finish.md) | 缓存初始曲线，后续按新消耗调整 |
| 逐轮更新 | [LiveGain](../policies/live_gain.md) | `observations` 声明缺失行，`decide` 使用当前有效状态 |

### 第二步　写最小可运行的策略

先通过 `reasoning_policy_factory` 直接接入，无需修改注册表。下面演示每次给消耗最少的开放请求一个时间片。示例只使用没有外部 Hold 的单池，平分按注册顺序。正式接入另需完成第三步。

```python
from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import PolicyDecision, Runner
from vbl_policies import Member, PolicyBatch, PreparedPolicy
from vbl_policies.common.scheduling import candidates

class LeastSpent:
    needs_prompt = False

    def prepare(self, batch):
        return PreparedPolicy(LeastSpent(), "least_spent")

    def decide(self, context):
        pool = context.snapshot
        ids, slots = candidates(pool, 1)
        if not ids or not slots or not pool.unallocated:
            return PolicyDecision()
        key = min(ids, key=lambda k: pool.queries[k].consumed)
        q = pool.queries[key]
        amount = min(16, pool.unallocated, q.hard_cap - q.consumed)
        return PolicyDecision(
            (Grant(key, amount),),
            diagnostics={"selected": key, "grant": amount},
            expected_consumed={k: pool.queries[k].consumed for k in ids},
        )

batch = PolicyBatch(tuple(Member(k, k, 32) for k in "ab"), 32, 256)
with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", batch.budget))
    for m in batch.members:
        rt.add_query(QuerySpec(m.query_id, "p", m.hard_cap), FakeRequest(40))
    with Runner(rt, "p", LeastSpent().prepare(batch).policy) as runner:
        runner.run()
    rt.assert_invariants()
    assert [q.consumed for q in rt.snapshot("p").queries.values()] == [16, 16]
```

在仓库根目录设置 `PYTHONPATH=src`。示例中的 Runtime 只属于测试驱动。正式 Policy 通过 `PolicyDecision` 提议操作，不能直接调用 Runtime 或后端。每批重建调度状态。冲突时读取新快照，只依据已成功提交的操作更新不可逆状态。无可执行动作时区分等待、主动停止和额度耗尽，避免反复空转。

### 第三步　注册、配置与训练

1. 在方法包暴露工厂。免训练方法加入 `METHODS`，在 `build_factory` 明确分发并拒绝权重，不能落到 RoundRobin。学习型方法加入 `LEARNED`，自动进入 `METHODS`，实现 `load(checkpoint, **options)` 和 `prepare_options(cfg, meta, model_dir, model_sha, options, generation_protocol)`。后者只做校验与绑定，不能修改共享配置或读取测试数据。
2. 工厂按需声明 `needs_prompt`，`prepare(PolicyBatch)` 返回带正式 ID 的 `PreparedPolicy`。配额以内部 Query ID 为键。工厂可以持有冻结权重，不能保留上一批结果来给下一批调参。
3. 共享来源接口参考 [GreedyFinish](../../src/vbl_policies/greedy_finish/training/prepare.py)，方法声明 `preparation_spec`、`prepare` 和 `fit_prepared`。只允许读取兼容的[公共原始轨迹](shared-trajectories.md)，使用条数和长度应预先声明。记录公共采集和私有准备成本。禁止跨方法复用特征、补答、评分、标签、训练缓存或权重。需要前缀特征和补答时，可参考 [LiveGain](../../src/vbl_policies/live_gain/training/__init__.py)。
4. 在 `configs/policies` 新增与 ID 同名的配置，`method_id` 必须相同。添加[实验配置](../../experiments/gsm8k/qwen2.5-1.5b-instruct/train/live_gain.json)和[预测器配置](../../configs/predictors/live_gain/qwen2.5-1.5b-instruct.json)。训练配置引用 `../base.json`。运行配置在同模型的 `main.json` 增加方法条目，引用实验目录的 `collect.json` 产物。`trajectory_version` 指向公共来源，`predictor_version` 指向训练输出。
5. 更新[方法目录](../policies/README.md)，以 [GreedyFinish](../policies/greedy_finish.md) 为八章模板。至少提供一个手算例子、可运行命令、权重兼容条件、实测结果和局限。试训脚本与产物进入项目外独立临时目录，复核和汇报后清理。正式发布按[实验指南](experiments.md)管理。

## 3. 线上信息和训练隔离

| 可以使用 | 禁止用于正式在线分配 |
|---|---|
| 模板渲染后的输入、当前已提交前缀、账本状态、事件、获准的模型观测 | 参考答案、评分器、未来 Token、完整真实长度、测试集标签或离线分支结果 |
| 样本键用于关联、记账、复核 | 按题号查难度表、答案、历史成绩或针对测试顺序写规则 |
| 冻结的私有预测头、批内已提交状态的数值缓存 | 第二份基础模型、未计费的试答、重复采样挑结果、跨批测试反馈更新 |
| 训练阶段按协议生成私有标签，独立回放用于诊断 | 读取测试结果挑权重、K、Q、阈值或报告种子 |

使用模型特征的方法在工厂中声明 [`feature_requirement`](model-compatibility.md#策略怎样声明能力)。声明要覆盖整轮运行可能访问的全部位置，包括初始位置、已提交前缀、训练宽度和恢复采样需求。运行环境和提供者由实验与后端检查。策略不得按模型名、固定隐藏层宽度或引擎环境变量选择路径。

需要 Hidden State 时通过 `FeatureRequest(query_id, consumed)` 读取同一生成请求，检查行序和位置 $P+a-1$。零授权观测可以产生 Prefill 开销。不得用额外生成 Token 推进状态，不得持久化本次临时观测张量。离线因果提取只能用决策时可见的位置。若使用其他模型、外部检索或额外推理，另设资源条件并计入开销。

## 4. 同一张结果表要固定什么

以下为当前 [GSM8K 主矩阵](../../experiments/gsm8k/qwen2.5-1.5b-instruct/base.json)的口径。更换数据集或基础模型时，新建矩阵并重新冻结这些字段。

| 对齐项 | 当前约定 |
|---|---|
| 数据与分批 | 相同版本、样本 ID、顺序、批大小 32。1,319 题共 42 批，末批 7 题。不得按方法重排、丢弃难题或跨批借额 |
| 生成条件 | 相同权重指纹、Tokenizer、模板、BF16、后端与补丁、上下文、EOS 和停止条件。推理温度 0.7、top-p 0.95，生成种子 0、1、2 |
| 推理账本 | 每批实际题数乘以用户指定的平均预算。Qwen 单题上限 512，DeepSeek 单题上限 1536。每批单独结算。未用额度保留为未用，不能当作实耗 |
| 补答与评分 | [同一 Workflow](../../configs/workflows/reasoning.json)，每题独立预留 16，策略停止后允许一次约束贪心补答。相同契约、评分器、容差和分母，合法错误答案不重试 |
| 学习条件 | 统一 6,000 道训练原题与 700 道验证原题，按题隔离。当前选模 400、独立回放 300。独立回放不参与调参。训练抽样、窗口、标签和网络可不同，公开实际采样量与成本 |
| 方法变量 | 允许不同分配公式、K、Q、W、是否停推和观测频率，需预先声明。跨预算复用同一匹配权重。研究单个因素时固定其他因素并单列消融 |
| 对照 | 学习型方法默认同时运行 RoundRobin 和 Fixed。尽量将候选放入同一运行矩阵，使用相同记录级别、资源限制与计时口径 |

举例，7 题尾批在 128 档只有 896 个推理 Token，另预留 112 个补答 Token。某题用 10 个 Token 自然结束，余下授权按账本回池。Fixed 可让余额闲置，在线策略可以再分配。该差异属于算法效果。不能用补答池给任何方法增加推理额度。

同预算只保证额度上限一致。报告每档每种子的最终正确数和可评分数、自然 EOS、直接正确、补答次数与 Token、零推理、推理实耗和余额。比较速度时同时披露硬件、预热、记录级别、总墙钟及观测、预测、求解开销，避免把已含在墙钟里的分项重复相加。训练和采集成本另列。同一生成种子不保证不同调度的输出路径完全相同。

## 5. 合入与发布检查

### 测试分层规范

每次推送或提交 PR 时，[GitHub Actions](../../.github/workflows/core.yml) 独立执行 L1 和 L2。两层运行同一套 pytest 用例，环境决定哪些测试可以执行。Pages 发布成功不能代替 CI 通过。

| 层级 | 环境 | 新方法应验证的内容 |
|---|---|---|
| L1 基础 | Python 3.10 和 3.12，只有 dev 依赖 | 用 Fake 和合成数据检查预算守恒、调度边界、轨迹读写与方法契约。导入框架和免训练策略时不得依赖 PyTorch。 |
| L2 扩展 | Python 3.12，dev 加 CPU 版 PyTorch、NumPy 和 safetensors | 用微型编码器和合成轨迹验证特征、标签、拟合、权重保存与重载。无需下载模型或数据集。 |
| L3 集成 | 本地 GPU、真实权重和相应后端 | 改动模型接入、状态对齐或生成路径时，以及正式实验前，按[后端指南](backend.md#6-验证补丁版-vllm)验证位置、暂停续额和预算边界。 |

在独立的 Python 3.12 环境中从仓库根目录复现前两层。以下命令适用于 Linux，使用临时环境以免更改现有 GPU 环境。

```bash
(
  set -e
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  export UV_PROJECT_ENVIRONMENT="$work/venv"
  uv sync --python 3.12 --locked --extra dev
  uv run --no-sync python -m pytest -q -rs
  uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --torch-backend cpu torch==2.13.0 numpy==2.5.5 safetensors==0.8.0
  uv run --no-sync python -m pytest -q -rs
)
```

- 在最先使用可选依赖的测试函数或夹具中，先调用 `pytest.importorskip("torch")`，再导入依赖它的项目模块。需要读写权重时同样检查 `safetensors`。只有整个文件都依赖该包时才在模块级跳过。
- L2 先检查训练依赖可以导入且 PyTorch 为 CPU 版。查看 `-rs` 输出，确认新增训练用例实际执行。不得用跳过掩盖断言失败或缺少项目模块。
- PR 中分别报告各层的通过、跳过、失败数量和未运行原因。L3 记录模型、后端与关键参数，临时权重和采样产物放在仓库外。

在仓库根目录运行。下列测试已纳入默认 pytest 发现范围。

```bash
export PYTHONPATH=src
.venv/bin/python -m pytest -q tests/experiments/test_policy_contract.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests examples scripts adapters tools
.venv/bin/ruff format --check src tests examples scripts adapters tools
.venv/bin/mypy src
```

- [ ] Fake 测试覆盖手算、尾批、零预算、提前 EOS、余量不足、并列、冲突重试、批次隔离和异常清理。在线预测另测错位、等待恢复、缓存开关。训练另测标签掩码、协议错配、权重损坏与跨方法拒载。
- [ ] 运行 [小规模真实后端验证](../policies/live_gain.md#73-运行与接入)和[后端位置测试](../../tests/backends/test_vllm_alignment.py)。用 `--check` 预检配置，试训默认使用开发集，`--limit` 截取前 N 题与首个种子，正式测试使用 `--formal`。预检不启动 GPU，不能代替真实生成。全量前冻结参数和版本。
- [ ] 核对 `manifest.json` 的 setting、方法参数、模型和源码摘要、依赖、补丁及训练指纹。跨运行比较排除方法字段和机器路径后逐项检查共同条件，不能只比较版本名。核对每个预算和种子的 `completed.json`、样本键、顺序、覆盖和账本。中断或损坏单元先修复，不能只报告成功子集。
- [ ] 审查提交差异是否仅涉及第 1 节允许范围。不同条件或利用真实未来信息的 Oracle 必须单独标示，不进入主排名。

**自动检查的边界**　[契约测试](../../tests/experiments/test_policy_contract.py)核对注册、方法文档、正式矩阵、训练题数和源码直接导入。[运行入口](../../src/vbl_experiments/runner.py)检查模型、所有者、试训限制、发布文件摘要、训练题集、验证题集和选模回放划分指纹（单方法运行也检查）。[归档校验](../../src/vbl_experiments/validation.py)检查预算与结果一致性。Python 导入检查无法阻止动态加载、私自读盘、测试集调参或改动公共配置后只跑某个方法。上述人工复核仍然必要。
