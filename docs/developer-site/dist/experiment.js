// Render one complete script. Only declarative field names and paths come from
// text inputs. They are encoded as Python string literals, never evaluated here.
function buildExperiment(config) {
  const {data,model,engine,format,method,fields}=config;
  const fake=model==="fake", vllm=!fake && engine==="vllm";
  const own=data==="own", customPolicy=method==="least_served";
  const quoted=value=>JSON.stringify(value);
  const file=own?fields.file:"examples/data/"+data+"_sample.jsonl";
  const mapping=own?fields:{id:"id",question:"problem",answer:"solution"};
  const options={
    format:data==="gsm8k"?"gsm8k":"jsonl",
    path:file,
    dataset_id:own?fields.version:data+"-demo-v1",
    split:own?fields.split:"test",
  };
  if(data!=="gsm8k"){
    options.id_field=mapping.id;
    options.input_fields={question:mapping.question};
    options.answer_field=mapping.answer||null;
  }
  const settings=Object.entries(options).map(([key,value])=>
    "    "+quoted(key)+": "+(value===null?"None":quoted(value))+",").join("\n");
  const numbers=format==="boxed"?["\\boxed{56}","\\boxed{0}"]:["#### 56","#### 0"];
  const ctor=vllm?"VLLMBackend":"TransformersBackend";
  const realImport=vllm?"from vbl.backends.vllm import VLLMBackend":"from vbl.backends.transformers import TransformersBackend";
  const device=vllm?"":engine==="cpu"?', device="cpu", dtype="float32"':', device="cuda", dtype="bfloat16"';
  const parts = {};
  parts.imports=`from pathlib import Path
from tempfile import mkdtemp
${fake?"":"import os\n"}
from examples.numeric_data import dataset, references, sha256
from vbl import VBLRuntime
${fake?"from vbl.backends import FakeBackend":realImport}
from vbl_evaluation import Evaluator
${customPolicy?"":"from vbl_policies import build_factory\n"}from vbl_tasks import NumericTask
from vbl_workflows import AnswerBudget, ReasoningWorkflow, RunWriter${fake?", ScriptedModelAdapter":""}`;
  parts.data=`# 数据集 · 只将题目映射到模型输入
config = {
${settings}
}
source = dataset(config)
digest = sha256(source.path)
out = Path(mkdtemp(prefix="vbl-guide-")) / "run"
meta = {"dataset": config, "sha256": digest, "limit": None}`;
  parts.task=`# 任务 · 提示词和解析规则成对切换
task = NumericTask.${format==="boxed"?"boxed":"hash_numeric"}()`;
  parts.model=fake?`# 模型与引擎 · 预设输出不读取参考答案
backend = FakeBackend()
${own?`adapter = ScriptedModelAdapter({
    row.task_input.sample_id: ${quoted(numbers[1])} for row in source
})`:`adapter = ScriptedModelAdapter(
    reasoning={"demo-1": ${quoted(numbers[0])}, "demo-2": "unfinished"},
    answers={"demo-2": "120"},
)`}`:
`# 模型与引擎 · 使用同一个后端提供的适配器
model_path = os.environ["VBL_MODEL"]
backend = ${ctor}(
    model_path${device},
    max_model_len=2048,
)
adapter = backend.model_adapter
print("EOS", sorted(adapter.eos_ids))
print("context", adapter.context_window.effective_limit)`;
  parts.method=customPolicy?`# 无状态策略 · 修改 decide 即可试验自己的分配算法
${policyCode}`:`# 策略 · 每批创建独立实例
policy = build_factory(${method==="fixed"?'"fixed"':'"round_robin", quantum=8, capacity=2'})`;
  parts.run=`# 工作流 · 引擎只加载一次，尾批按实际题数计算总额
with VBLRuntime(backend) as rt, RunWriter(out, metadata=meta) as writer:
    flow = ReasoningWorkflow(
        rt, adapter, task,
        ${customPolicy?"reasoning_policy=LeastServed()":"reasoning_policy_factory=policy"},
        answer_budget=AnswerBudget.guaranteed(16),
        finalization_mode="prompt_only",
        event_dir=out / "events",
    )
    for batch in source.iter_batches(batch_size=2):
        result = flow.run(
            batch.inputs,
            total_budget=${fake?32:80} * len(batch.inputs),
            reasoning_hard_cap=${fake?64:128},
        )
        writer.append(result)
        print("tokens", result.total_output_tokens, "/", result.plan.total_budget)
        for pred in result.predictions:
            print(pred.sample_id, pred.answer_source, pred.final_answer.canonical)`;
  parts.evaluate=`# 评估 · 关闭写入器后，按相同的数据版本取回标签
if sha256(source.path) != digest:
    raise ValueError("dataset changed during generation")
report = Evaluator().evaluate_run(out, references(source, None))
report.save(out / "evaluation")
print("accuracy", report.accuracy)
print("run", out)`;
  const code=Object.values(parts).join("\n\n")+"\n";
  const modelPath={qwen:"models/llm/Qwen2.5-1.5B-Instruct",deepseek:"models/llm/DeepSeek-R1-Distill-Qwen-1.5B",local:"/path/to/local-model"}[model];
  const cmd=fake?"PYTHONPATH=.:src python3 vbl_demo.py":
    'export VBL_MODEL="'+modelPath+'"\nexport HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1' + (vllm?" VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0":"") + '\nPYTHONPATH='+(vllm?".deps/vllm:":"")+'.:src .venv/bin/python vbl_demo.py';
  return {parts,code,cmd};
}

function setupExperiment() {
  const form=$("#experiment-config");
  const fields=$("#own-fields");
  const engine=$("#exp-engine");
  const output=$("#experiment-output");
  const labels={data:"数据集",task:"任务",model:"模型与后端",method:"策略",run:"工作流",evaluate:"评估"};
  let section="all";
  function update(focus) {
    const data=$("#exp-data").value, model=$("#exp-model").value;
    const fake=model==="fake",own=data==="own";
    fields.hidden=!own;
    fields.disabled=!own;
    engine.disabled=fake;
    $("#exp-engine-label").hidden=fake;
    const values=Object.fromEntries(Array.from($$("input",fields),el=>[el.name,el.value.trim()]));
    const bad=own&&(["file","version","split","id","question"].some(k=>!values[k])||
      new Set([values.id,values.question,values.answer]).size!==3);
    $("#exp-alert").hidden=!bad;
    $("#exp-download").disabled=bad;
    output.hidden=bad;
    if(bad)return;
    const format=$("#exp-format").value;
    const result=buildExperiment({data,model,format,engine:engine.value,method:$("#exp-method").value,fields:values});
    const key=focus==="engine"?"model":focus==="format"?"task":focus;
    if(key) section=key;
    const whole=section==="all";
    editor("experiment-code",whole?"vbl_demo.py":labels[section]+" · 代码片段",whole?result.code:result.parts[section]);
    select("[data-part]","part",section);
    $("#exp-download").onclick=()=>download("vbl_demo.py",result.code);
    $("#experiment-command").textContent=result.cmd;
    $("#experiment-help").textContent=fake?
      (own?"脚本模型为每题固定输出 0，适合检查字段映射与评分流程。真实答题请改用本地模型。":
      "使用项目的两道演示题。脚本模型每个字符计一个测试 Token，第一题直接作答，第二题补答。"):
      (engine.value==="vllm"?"使用项目的补丁版 vLLM 0.31.0 和 CUDA。":"使用项目的 Transformers 环境和"+(engine.value==="cpu"?" CPU。":"支持 bfloat16 的 CUDA 设备。"))+
      "请将 VBL_MODEL 改为实际权重目录。每题总额 80，其中 16 个预留给补答。";
    $("#experiment-check").textContent=fake&&!own?
      "预期输出 "+(format==="boxed"?"23":"20")+" / 64 Token，demo-1 为 natural，demo-2 为 forced，准确率 1.0。此结果仅验证流程。":
      "核对终端输出的 Token 消耗、每题答案来源与结果目录。没有可评分标签时，accuracy 为 None。";
  }
  form.addEventListener("change",e=>{if(e.target.tagName==="SELECT")update(e.target.name)});
  fields.addEventListener("input",()=>update("data"));
  form.addEventListener("submit",e=>e.preventDefault());
  $$("[data-part]").forEach(b=>b.onclick=()=>update(b.dataset.part));
  update();
}
