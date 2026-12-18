# 从零开发一个VBL预算分配算法

第一次接触 VBL，可以先完成一个小实验。两道题共享 256 个推理 Token，A 在第 50 个 Token 结束，B 还需要继续推理。你会写一个策略，把 A 用不完的额度分给 B，并用断言证明没有超支。只需 Python 3.10+ 和项目源码，使用 Fake 后端，无需下载模型、数据集或训练权重。

## 1. 先看清一笔预算去哪了

在项目根目录运行已有的 [RoundRobin 示例](../../examples/13_round_robin.py)。

```bash
PYTHONPATH=src python3 examples/13_round_robin.py
```

```text
fixed [('A', 50, 1, 78), ('B', 128, 1, 0)] 2
round_robin [('A', 50, 4, 14), ('B', 206, 13, 0)] 2
```

每个元组依次是题号、推理实耗、授权次数和回收量。最后的 2 是两题补答合计消耗，另行记账。

- Fixed 先给每题 128。A 交回 78，B 的额度仍为 128，推理池最终剩 78。
- RoundRobin 每次最多给 16。A 第四次只用 2 就结束，交回 14。其余 64 从未授给 A。B 最终可用 206，推理池剩 0。

由此可以区分三个量。**授权**是暂时划给请求的额度，**消耗**是实际生成量，**回收**让未用额度重新可分配。把每次授权相加有可能重复计算回收的部分。

想逐步查看这些动作，可以先运行 [手动控制](../../examples/01_manual_control.py) 和 [增量事件](../../examples/05_incremental_observation.py)。

## 2. 写下自己的决策规则

新策略叫 LeastSpent，优先服务已经消耗最少的请求。限制为单池、无外部暂停、同一时间一个活跃请求。它适合学习接口，不追求吞吐。

1. 只考虑开放、没有剩余授权或在途生成、仍有个人额度且未被策略暂停的请求。
2. 按已消耗量升序排列，相等时保持注册顺序。
3. 给排首的请求最多 Q 个 Token，同时受池余额和个人剩余上限约束。
4. 没有可执行动作就返回空决策。由 Runner 根据运行状态继续执行、等待或结束。

例如 Q=16，A 和 B 各消耗了 16，池里只剩 5。若 A 排在前面且个人还能用 3，先给 A 3，之后 B 最多再拿 2。策略无需知道两题还要多久才结束。

## 3. 写一个能自测的策略

在仓库根目录直接执行整段命令。代码通过标准输入运行，不在项目里生成脚本或结果。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 - <<'PY'
from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl.control import PolicyDecision
from vbl_policies import PreparedPolicy
from vbl_policies.common.scheduling import candidates, grants, positive, proposal
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


class LeastSpent:
    needs_prompt = False

    def __init__(self, quantum=16):
        self.quantum = positive(quantum, "quantum")

    def prepare(self, batch):
        return PreparedPolicy(LeastSpent(self.quantum), "least_spent")

    def decide(self, context):
        pool = context.snapshot
        ids, slots = candidates(pool, 1)
        if not ids or not slots or not pool.unallocated:
            return PolicyDecision()
        order = sorted(ids, key=lambda k: pool.queries[k].consumed)
        ops = grants(pool, order, slots, self.quantum)
        return proposal(context, ids, ops, ranking=order)


def run(factory, budget, a, b):
    inputs = [TaskInput(k, {"question": k}) for k in ("A", "B")]
    model = ScriptedModelAdapter({"A": "?" * a, "B": "?" * b}, {"A": "1", "B": "2"})
    with VBLRuntime(FakeBackend()) as rt:
        workflow = ReasoningWorkflow(
            rt, model, NumericTask(), reasoning_policy_factory=factory,
            answer_budget=AnswerBudget.guaranteed(16),
        )
        result = workflow.run(inputs, reasoning_budget=budget, reasoning_hard_cap=256)
        rt.assert_invariants()
        used = [p.reasoning.output_tokens for p in result.predictions]
        assert sum(used) <= budget
        print(result.reasoning.method_id, used, "unused", budget - sum(used))
        return used


policy = LeastSpent()
assert run(None, 256, 50, 300) == [50, 128]
assert run(policy, 256, 50, 300) == [50, 206]
assert run(policy, 37, 100, 100) == [21, 16]
assert run(policy, 64, 5, 7) == [5, 7]
PY
```

预期输出如下。

```text
fixed [50, 128] unused 78
least_spent [50, 206] unused 0
least_spent [21, 16] unused 0
least_spent [5, 7] unused 52
```

第三行验证并列和不足一个时间片的尾款，第四行验证所有请求都结束后允许留余额。试把 `LeastSpent()` 改为 `LeastSpent(8)`，再试 32。先手算第三行，Q=32 时应调整为 [32, 5]。改动 Q 就能改变分配结果，应随实验记录。

### 哪些代码属于算法

只有类定义和其决策依赖属于方法。函数 `run` 是测试驱动，里面的预设长度、答案和模型不能传给策略。真实任务沿用公共 Workflow 的模板、停止规则、补答和评分。

| 调用位置 | 应关注什么 |
|---|---|
| [prepare](../../src/vbl_policies/preparation.py) | 工厂每批构造新策略，返回方法 ID。跨批只保留冻结配置和权重 |
| [decide](../../src/vbl/control/policy.py) | 读取当前快照和已提交事件，使用内部 Query ID 提议动作 |
| [candidates、grants、proposal](../../src/vbl_policies/common/scheduling.py) | 筛候选、限制额度、附带预期消耗和诊断。排序是本例的核心改动 |
| [Runner](../../src/vbl/control/runner.py) | 提交动作并推进后端。若发生冲突，按新快照重算。需要记忆上次服务顺序时参考 [RoundRobin](../../src/vbl_policies/round_robin/policy.py) 对已提交事件的处理 |

若出现空转，先检查是否有在途请求、未消费授权或暂停状态。若决定主动结束某题，应使用[控制接口](policy.md)显式表达停止意图，空决策只表示本轮没有动作。

## 4. 从手写规则走向学习型算法

先用固定的假预测值测试排序，再接入真实预测头。两个练习可以分开完成。

### 练习 A · 像 GreedyFinish 一样只预测一次

读 [GreedyFinish 的公式与训练方法](../policies/greedy_finish.md) 和 [决策代码](../../src/vbl_policies/greedy_finish/policy.py)。把上例的排序依据换成单位预期成本的完成概率。假设两个候选下一窗口完成概率分别是 0.6 和 0.5，预计成本分别是 15 和 10，分数为 0.04 和 0.05，应先给第二题。

在初始 Prefill 后读取完整提示最后位置的向量，每题预测一条完成曲线。续额时只用已发生的消耗更新条件概率。测试首轮后改变消耗时排序可以变化，同一题无需重复提取初始向量。为生存概率为零和所有得分均为零定义回退行为。

### 练习 B · 像 LiveGain 一样逐轮更新

读 [LiveGain 的标签与停止规则](../policies/live_gain.md)、[滚动调度](../../src/vbl_policies/common/rolling.py) 和 [单模型观测](backend.md)。通过 `observations` 声明需要的状态，在 `decide` 使用匹配当前前缀的结果。生成了 t 个 Token 时，向量必须已包含第 t 个 Token。等待后端对齐，不能额外生成一个 Token 来获取向量。

例如立即作答、再推理 16、32 个 Token 的预测正确率为 0.6、0.5、0.8。对应收益为 0、−0.1、+0.2。写测试确保首窗负收益不会直接抹掉远期正收益。再检查未变化前缀的预测能复用、变化后失效、缓存开关不改变决策。只缓存允许保留的预测结果，避免跨轮持有后端张量。

两个练习都要将离线标签与在线输入分开。训练时可以使用标准答案和未来轨迹构造标签，特征只能看到对应决策位置。每个方法为指定基础模型独立训练，跨实验预算复用匹配的预测头。

## 5. 从原型到正式方法

1. **分包**　把类放到 `src/vbl_policies/least_spent/policy.py`，在包内暴露工厂。测试驱动改成 `tests/policies/` 下的断言。先补零预算、个人上限、冲突重试和批次隔离测试。
2. **注册**　在 [registry.py](../../src/vbl_policies/registry.py) 的 METHODS 添加免训练 ID，明确分发并拒绝权重。在 `configs/policies/least_spent.json` 写入 `{"method_id":"least_spent","quantum":16}`。上面的直接注入示例无需这一步。
3. **学习型扩展**　学习型 ID 加入 LEARNED，提供 load、prepare_options 和方法私有的 training 包。参考 [LiveGain 训练入口](../../src/vbl_policies/live_gain/training/__init__.py) 实现 `preparation_spec`、`prepare`、`fit_prepared`，配置放在 `configs/predictors/<id>/<model>.json`。免训练方法跳过。
4. **实验**　在 `experiments/<dataset>/<model>/main.json` 的 methods 中注册方法。学习型另加 `train/<id>.json`，用 `trajectory_version` 指向[公共采集版本](shared-trajectories.md)。按[实验指南](experiments.md)使用公共脚本。开发验收先明确指定独立开发数据，默认使用开发集，`--limit` 可限制数量。正式测试须显式指定 `--formal`，且不能截断。
5. **交付**　按 [GreedyFinish](../policies/greedy_finish.md) 的章节撰写方法说明并更新[方法索引](../policies/README.md)。记录参数、适用模型、实耗、失败案例和验证范围。试训放项目外临时目录，汇报后清理。

在安装开发依赖的环境中运行以下检查，随后按[公平对比规范](algorithm-development.md)执行完整回归和真实后端验收。

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/policies tests/experiments/test_policy_contract.py
```

如果实现需要改变记账、观测、生成、评分或公共脚本，先把需求拆成独立的框架改动，回归受影响方法。算法参数可按研究目标调整，记录具体值和选择依据即可。对单因素作结论时，再固定其他变量。
