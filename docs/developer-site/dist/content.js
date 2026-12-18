function demoSource(method, length) {
  const fixed = method === "fixed";
  const name = fixed ? "FixedPolicy" : "RoundRobinPolicy";
  return `from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from vbl_policies import ${name}

policy = ${name}(${fixed ? "" : "quantum=16, capacity=2"})
with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 256))
    for qid, n in [("A", ${length}), ("B", 300)]:
        query = QuerySpec(qid, "p", 256)
        rt.add_query(query, FakeRequest(n))
    with Runner(rt, "p", policy) as runner:
        runner.run()
    s = rt.snapshot("p")
    a, b = s.queries["A"], s.queries["B"]
    print(a.consumed, b.consumed)
    print(s.unallocated)`;
}

const policyCode = `from vbl import Blocker, Grant, Lifecycle
from vbl.control import PolicyContext, PolicyDecision


class LeastServed:
    def decide(self, ctx: PolicyContext) -> PolicyDecision:
        s = ctx.snapshot
        ready = [
            q for q in s.queries.values()
            if q.lifecycle is Lifecycle.OPEN
            and not q.remaining and not q.in_flight
            and Blocker.POLICY_HOLD not in q.blockers
            and q.consumed < q.hard_cap
        ]
        if not ready or not s.unallocated:
            return PolicyDecision()

        q = min(ready, key=lambda q: q.consumed)
        n = min(2, s.unallocated, q.hard_cap - q.consumed)
        return PolicyDecision(
            (Grant(q.query_id, n),),
            expected_consumed={q.query_id: q.consumed},
        )`;

const lessons = [
  {
    tab: "快速开始", title: "从同一条请求继续生成", file:"quickstart.py",
    summary: "在项目根目录使用 Python 3.10 或更高版本。核心库和 FakeBackend 只依赖标准库，无需模型权重或 GPU。",
    points: [
      "创建总额为 8 的池，注册一条自然长度为 5 的模拟请求。先发 2 个 Token，推进两步后，请求进入 waiting_budget。",
      "再发 3 个 Token。请求从之前的进度继续，输出累计达到 5，整个过程只做一次 Prefill。"
    ],
    command: "PYTHONPATH=src python3 quickstart.py", output: "waiting_budget\n5 1",
    code: `from vbl import Grant, PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest

with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 8))
    rt.add_query(QuerySpec("A", "p", 8), FakeRequest(5))

    rt.apply("p", Grant("A", 2))
    for _ in range(2):
        rt.step()
    print(rt.snapshot("p").queries["A"].status)

    rt.apply("p", Grant("A", 3))
    for _ in range(3):
        rt.step()
    result = rt.result("A")
    print(len(result.token_ids), result.prefill_count)
    assert rt.snapshot("p").unallocated == 3`
  },
  {
    tab:"编写 Policy", title:"优先照顾输出较少的请求", file:"least_served.py",
    summary:"只要实现 decide(ctx) 方法，就可以把自己的算法交给 Runner。这个策略每次选一条请求，最多发 2 个 Token。",
    points:[
      "筛选未终止、未暂停、无余额且没有在途许可的请求，排除已达硬上限的账户。",
      "按 consumed 从小到大选择。相同消耗时，min 保留注册顺序。剩余预算不足 2 时只发可用的部分。",
      "暂时无法授权就返回空决策。只有在计划提交成功后，账本才会改变。"
    ],
    command:"PYTHONPATH=src python3 -c 'from least_served import LeastServed; print(LeastServed().__class__.__name__)'",output:"LeastServed",
    code:policyCode
  },
  {
    tab:"接入 Runner", title:"用两个请求验证预算分配", file:"test_policy.py",
    summary:"将上一步保存的 least_served.py 与本文件放在项目根目录。用固定长度的请求做确定性测试，可以把调度错误和模型波动区分开。",
    points:[
      "A 只需要 3 个 Token，B 需要 10 个，池总额为 8。A 结束后，未消费的额度会自动退还。",
      "断言 A 和 B 的实际输出分别是 3 和 5，并用 invariant_total 验证预算守恒。",
      "runner.history 保存计划回执和诊断信息。需要按前缀预测时，再开启 track_prefixes。"
    ],
    command:"PYTHONPATH=src python3 test_policy.py",output:"budget_exhausted\n3 5",
    code:`from vbl import PoolSpec, QuerySpec, VBLRuntime
from vbl.backends import FakeBackend, FakeRequest
from vbl.control import Runner
from least_served import LeastServed

with VBLRuntime(FakeBackend()) as rt:
    rt.create_pool(PoolSpec("p", 8))
    for name, length in [("A", 3), ("B", 10)]:
        query = QuerySpec(name, "p", hard_cap=10)
        rt.add_query(query, FakeRequest(length))

    with Runner(rt, "p", LeastServed()) as runner:
        print(runner.run().value)
    s = rt.snapshot("p")
    a, b = s.queries["A"], s.queries["B"]
    print(a.consumed, b.consumed)
    assert (a.consumed, b.consumed) == (3, 5)
    assert s.invariant_total == s.consumed == 8`
  },
  {
    tab:"接入 Workflow", title:"在数值问答里替换策略", file:"workflow_demo.py",
    summary:"沿用 least_served.py，把自定义策略传给 ReasoningWorkflow。这里用脚本模型固定两条输出，分别统计推理和补答消耗。",
    points:[
      "reasoning_policy 接收策略实例。使用内置方法时可改传 reasoning_policy_factory=build_factory(\"round_robin\")，两个参数互斥。",
      "推理预算为 8，另为每题预留 16 个补答 Token。只有需要补答的样本才消耗作答池额度。",
      "参考答案只交给 Evaluator。完整的数值任务、补答与评分流程见 examples/10_numeric_workflow.py。"
    ],
    command:"PYTHONPATH=src python3 workflow_demo.py",output:"8 2",
    code:`from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_tasks import NumericTask, TaskInput
from vbl_workflows import (
    AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter,
)
from least_served import LeastServed

inputs = [TaskInput(k, {"question": k}) for k in ("A", "B")]
model = ScriptedModelAdapter(
    {"A": "?" * 3, "B": "?" * 10}, {"A": "1", "B": "2"}
)
with VBLRuntime(FakeBackend()) as rt:
    workflow = ReasoningWorkflow(
        rt, model, NumericTask(),
        reasoning_policy=LeastServed(),
        answer_budget=AnswerBudget.guaranteed(16),
    )
    result = workflow.run(
        inputs, reasoning_budget=8, reasoning_hard_cap=10
    )
    print(result.reasoning.consumed, result.answering.consumed)`
  }
];

const methods = [
  ["Fixed","固定分配","fixed","none","按注册顺序均分总额，余数依次分给排在前面的请求。也可以显式给出每条请求的配额。只发放一次，适合作为基线。提前结束返还的额度留在池中。"],
  ["RoundRobin","轮转分配","round_robin","none","优先给最久未获授权的请求续额。quantum 限制每次发放量，capacity 限制同时持有额度或在途许可的请求数。适合请求长度差异较大的批次。"],
  ["GreedyFinish","贪心完成","greedy_finish","initial","开局预测长度分布。后续按已消耗的长度更新条件完成概率，以完成概率和期望成本之比排序，优先处理更容易在有限预算内结束的请求。"],
  ["KnapsackFinish","背包完成","knapsack_finish","initial","开局预测自然完成长度分布，求解一次多选背包并发放完整配额。零配额题在观测后结束，推理输出为 0，提前结束的余额不再分配。"],
  ["GreedyGain","贪心增益","greedy_gain","initial","先给每题一个窗口，再比较所有可达端点的单位 Token 正净收益，允许跨多个窗口追加。生成前一次确定配额。"],
  ["LiveFinish","动态完成优先","live_finish","live","从补丁版 vLLM V1 读取已提交前缀的隐藏状态，用独立生存预测头估计各窗口完成概率。每轮重新解背包，只发放当前时间片。自然结束并不能保证答案正确。"],
  ["LiveCorrect","动态正确优先","live_correct","live","从补丁版 vLLM V1 读取当前隐藏状态。Qwen 示例中 65 维预测头分别估计自然 EOS、答案合规和条件正确率，滚动背包每轮最多给 8 题各 16 Token。补答单独评分。"],
  ["LiveGain","动态增益","live_gain","live","读取当前末位隐藏状态，在 Qwen 示例中预测 33 个端点的最终正确率。滚动背包比较相对立即作答的净收益，允许先降后升，默认每轮最多给 8 题各 16 Token。"]
];

const references = [
  ["VBLRuntime", "创建预算池与注册请求", "src/vbl/runtime.py", [
    ["VBLRuntime(backend)", "在 with 语句中管理后端、池与查询。多个池可共享一个后端，step() 按后端推进。"],
    ["create_pool(PoolSpec(pool_id, total_budget))", "固定池总额，单位为输出 Token。Prefill 不消耗这笔预算。"],
    ["rt.observe(pool_id, requests, expected_snapshot=…)", "显式观测已提交前缀，返回临时 FeatureBatch。按 FeatureRequest 的声明顺序读取，退出 with 即释放视图。请先检查后端的 model_features。"],
    ["add_query(QuerySpec(query_id, pool_id, hard_cap), request)", "注册单个请求并指定物理上限。on_exhaustion 默认是 Exhaustion.WAIT，可改为 Exhaustion.FINISH。"]
  ]],
  ["Operation", "发放、转移与暂停", "src/vbl/types.py", [
    ["rt.apply(pool_id, *operations)", "按顺序原子提交。同一笔计划要复用即将结束的请求余额，先显式回收，再分配。"],
    ["Grant(query_id, amount) / Reclaim(query_id, amount)", "从池中发放额度或回收未使用余额，无法取回已在途的额度。"],
    ["Transfer(source, target, amount)", "将一个请求的余额转给同池的另一个请求。不能超过目标 hard_cap。"],
    ["Hold(query_id) / Resume(query_id)", "暂停保留余额，恢复只解除暂停。Grant 不会自动解除 Hold。"],
    ["Finish(query_id)", "停止接受新许可，等在途许可结清后进入终态，余额自动退回，无法续跑。"]
  ]],
  ["PolicyContext", "读取策略输入与提交决策", "src/vbl/control/policy.py", [
    ["snapshot / events / last_result", "不可变池快照、截至当前快照的增量事件，以及上一个非空计划的回执。第一次决策时回执为 None。"],
    ["features", "实现 observations(context) 后，在 decide(context) 内读取本次观测。未请求特征时为 None。冲突重试可能重放尚未确认的增量事件。"],
    ["prefixes / query_data", "开启前缀追踪后用 prefixes.get(qid, ()) 读取累计输出。query_data 携带调用方提供的特征，禁止把参考答案作为在线特征。"],
    ["PolicyDecision(operations, diagnostics, expected_consumed)", "操作序列、可选诊断和对特定请求消费计数的前置条件。前缀变动时，消费前置条件能阻止过时计划提交。"]
  ]],
  ["Runner", "驱动执行与排查停滞", "src/vbl/control/runner.py", [
    ["Runner(runtime, pool_id, policy, *, every_tokens=1024)", "初始化、提交、等待额度和终态等事件会触发决策。every_tokens 设置额外的周期触发间隔，传 None 可关闭周期触发。"],
    ["run(max_steps=100000) / step()", "run 持续执行，所有请求结束时返回 COMPLETE。总额耗尽时优先返回 BUDGET_EXHAUSTED。step 至多推进一次，还可返回 PROGRESSED。"],
    ["WAITING_FOR_CONTROL", "仍有开放请求但都无法执行。检查余额与暂停状态，补发或恢复后可再次调用 run()。同步 Workflow 在这种情况下抛出 NoProgress。"],
    ["PlanRejected / NoProgress", "计划被拒绝时检查操作、上限与余额。连续 16 次冲突或超过步数上限会抛出 NoProgress。"]
  ]],
  ["PoolSnapshot", "核对账目与输出", "src/vbl/types.py", [
    ["rt.snapshot(pool_id)", "读取 unallocated、consumed、in_flight、queries 等。用 invariant_total 对照 total_budget。"],
    ["rt.result(query_id)", "查看 token_ids、停止原因 reason 和 prefill_count。只需要计数时，用 rt.token_counts(pool_id)。"],
    ["rt.subscribe(pool_id, after=0)", "用 drain(until=snapshot.event_sequence) 读取到快照对应的事件边界。默认保留 16384 条事件，游标过期会抛出 EventGap。"]
  ]],
  ["ReasoningWorkflow", "组装算法与任务", "src/vbl_workflows/workflow.py", [
    ["build_factory(method_id, **options)", "从 vbl_policies 导入，通过 reasoning_policy_factory 传给工作流。学习型方法需要匹配的预测器，三个初始预测方法、LiveCorrect 和 LiveGain 还需传入模型文件摘要 model_sha256，并启用补丁版 vLLM V1 观测。正式实验由 runner.py 检查协议并构建工厂。"],
    ["run(inputs, reasoning_budget=…, reasoning_hard_cap=…)", "指定全批推理预算和单题硬上限。使用独立补答池时，分别查看 reasoning.consumed 与 answering.consumed。"],
    ["BackendAdapter", "FakeBackend 用于 CPU 测试。真实模型可使用 Transformers 或项目指定的补丁版 vLLM。环境、能力与限制见 docs/guides/backend.md。"]
  ]],
  ["JsonlAdapter", "映射输入字段与分批", "src/vbl_datasets/jsonl.py · src/vbl_datasets/types.py", [
    ["JsonlAdapter(path, *, dataset_id, split, id_field, input_fields, answer_field)", "input_fields 的键是任务需要的名字，值是源文件的列名。标签与输入必须分开，answer_field=None 可读取无标签数据。"],
    ["source.iter_batches(batch_size=2)", "按文件顺序生成 Batch。每个 TaskInput 都有样本键。无标签行只进入 batch.inputs，不能用位置与 batch.references 对齐。"],
    ["SampleKey(dataset_id, split, sample_id)", "同一个 ID 在不同版本或划分中指向不同样本。更改文件内容后应更新版本。"]
  ]],
  ["NumericTask", "构造提示词并解析输出", "src/vbl_tasks/numeric.py · src/vbl_tasks/contracts/numeric.py", [
    ["NumericTask.boxed() / NumericTask.hash_numeric()", "选择成套的提示词和答案协议，分别要求方框答案或 #### 后的数值。"],
    ["task.build_prompt(item)", "读取 TaskInput.inputs 中的 question，返回 Prompt。模板渲染由下一层模型适配器处理。"],
    ["task.contract.resolve_reasoning(text) / resolve_final(text)", "前者提取自然答案，后者检查补答。返回的 AnswerResolution 包含 valid、status 与规范值 canonical。"]
  ]],
  ["ModelAdapter", "渲染模板与检查请求", "src/vbl/models/adapter.py · src/vbl_workflows/model_io.py", [
    ["ModelAdapter(model, max_model_len=None)", "从本地目录读取分词器和配置。已有后端时，直接复用 backend.model_adapter。"],
    ["adapter.render(user_content, *, policy, system_prompt)", "按消息策略渲染，默认使用 native_default。对渲染文本编码时设置 add_special_tokens=False，避免重复添加特殊标记。"],
    ["adapter.prepare(request, hard_cap, supported)", "检查词表、上下文长度与结构化输出能力。传入 Token ID 时要使用当前模型的分词器。"],
    ["adapter.decode(token_ids)", "默认跳过特殊标记。Workflow 按模型配置选择可见的回答区域，在 tagged 模式下保留并识别指定的思考标记。"]
  ]],
  ["Evaluator", "保存预测与离线评分", "src/vbl_workflows/artifacts.py · src/vbl_evaluation/evaluator.py", [
    ["RunWriter(directory, metadata=meta)", "由 vbl_workflows 提供，使用新的目录。在上下文内逐批调用 writer.append(result)，正常退出后再重评。"],
    ["Evaluator().evaluate(result.predictions, batch.references)", "逐题按完整样本键匹配参考答案。检查 report.scores 的 scorable 和 reason，核对 report.ratios 中各项指标的分子、分母。"],
    ["Evaluator().evaluate_run(directory, references)", "从已经归档的运行读取预测。传入相同版本的参考答案，可替换 NumericScorer 的容差，无需模型或 GPU。"]
  ]]
];
