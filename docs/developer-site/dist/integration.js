const csvSource = `from csv import DictReader
from io import StringIO

from vbl_datasets import Batch, Reference, Sample
from vbl_tasks import NumericTask, TaskInput


def csv_batches(file, batch_size=2):
    if batch_size < 1:
        raise ValueError("invalid batch size")
    seen, pending = set(), []
    reader = DictReader(file)
    for row in reader:
        sid = row["uid"].strip()
        if not sid or sid in seen:
            raise ValueError(f"invalid or duplicate uid at line {reader.line_num}")
        seen.add(sid)
        item = TaskInput(sid, {"question": row["stem"]}, "csv-v1", "test")
        answer = (row["target"] or "").strip()
        ref = Reference(item.key, answer) if answer else None
        pending.append(Sample(item, ref, reader.line_num))
        if len(pending) == batch_size:
            yield Batch(tuple(pending))
            pending = []
    if pending:
        yield Batch(tuple(pending))
    if not seen:
        raise ValueError("empty dataset")


file = StringIO("""uid,stem,target
q1,What is 7 times 8?,
q2,What is 5 minus 5?,0
q3,What is 1 plus 2?,3
""")
task = NumericTask.boxed()
for batch in csv_batches(file):
    print([item.sample_id for item in batch.inputs])
    print([(r.key.sample_id, r.answer) for r in batch.references])
    for item in batch.inputs:
        assert set(item.inputs) == {"question"}
        assert item.inputs["question"] in task.build_prompt(item).content
`;

const choiceSource = `from vbl import VBLRuntime
from vbl.backends import FakeBackend
from vbl_datasets import Reference
from vbl_evaluation import Evaluator, Judgment
from vbl_tasks import AnswerResolution, FinalizationSpec, Prompt, TaskInput
from vbl_workflows import AnswerBudget, ReasoningWorkflow, ScriptedModelAdapter


class ChoiceContract:
    name = "choice_ab@1"
    constraint = None

    def resolve_reasoning(self, text):
        line = text.strip().split("\\n")[-1]
        option = line[6:] if line.startswith("FINAL ") else ""
        return self.parse(text, option)

    def resolve_final(self, text):
        return self.parse(text, text.strip())

    def parse(self, text, option):
        if option not in ("A", "B"):
            return AnswerResolution(False, "invalid_choice", text)
        return AnswerResolution(True, "valid", text, "choice", option, option)


class ChoiceTask:
    contract = ChoiceContract()
    finalization = FinalizationSpec("\\nAnswer with A or B only.\\n")

    def build_prompt(self, item):
        x = item.inputs
        return Prompt(f"{x['question']}\\n{x['choices']}\\n"
                      "End with a new line FINAL A or FINAL B.")


class ChoiceScorer:
    def configuration(self):
        return {"method": "choice_exact"}

    def score(self, answer, reference):
        if reference not in ("A", "B"):
            return Judgment(None, "invalid_reference")
        if not answer.valid:
            return Judgment(False, "invalid_prediction")
        return Judgment(answer.canonical == reference)


inputs = [
    TaskInput("a", {"question": "2+3?", "choices": "A. 5  B. 6"}),
    TaskInput("b", {"question": "2*4?", "choices": "A. 4  B. 8"}),
]
model = ScriptedModelAdapter(
    {"a": "FINAL A", "b": "unfinished"}, {"b": "B"}
)
with VBLRuntime(FakeBackend()) as rt:
    flow = ReasoningWorkflow(
        rt, model, ChoiceTask(), answer_budget=AnswerBudget.guaranteed(4)
    )
    result = flow.run(inputs, total_budget=40, reasoning_hard_cap=16)

refs = [Reference(inputs[0].key, "A"), Reference(inputs[1].key, "B")]
report = Evaluator(ChoiceScorer()).evaluate(result.predictions, refs)
print([p.answer_source for p in result.predictions])
print(report.accuracy)
assert report.accuracy == 1.0
`;

// Walk through demo-1 in the two-row FakeBackend experiment.
const sampleStops = [
  ["源文件拆成两路","JsonlAdapter 将 problem 映射到 question，solution 单独保存为参考答案。样本 ID 贯穿整个过程。",
    'id = "demo-1"\nproblem = "What is 7 times 8?"\nsolution = 56\n\nTaskInput.inputs\n  question = "What is 7 times 8?"',
    "查看字段映射","arch-dataset"],
  ["任务决定怎样提问","NumericTask.boxed() 将问题填入模板，要求模型把最终数值放进方框。任务同时声明如何识别答案。",
    'Prompt.content  ·  节选\n\nSolve the following math problem step by step. …\n\nProblem:\nWhat is 7 times 8?',
    "查看任务接口","arch-task"],
  ["适配器准备请求","脚本模型按字符编码。替换成真实模型时，ModelIO 调用模型自己的模板和分词器，将输入和采样参数组合成 GenerationRequest。",
    'ScriptedModelAdapter\n  输入长度     168\n  请求类型     FakeRequest\n\n同题真实模板\n  Qwen         67 tokens\n  DeepSeek     43 tokens',
    "对比真实模型","arch-model"],
  ["工作流分配两个池","两题共有 64 个输出额度，保证每题可补答 16 个。剩下的 32 个由推理策略分配。第二题稍后会用到补答池。",
    'ReasoningWorkflow\n  total_budget       64\n  reasoning_budget   32\n  answer_budget      32\n\nFixed · demo-1       16',
    "查看两阶段编排","arch-workflow"],
  ["在许可下逐步生成","Runtime 维护唯一账本。FakeBackend 每输出一个测试 Token 就结算一次。第一题用掉 10 个，结束时退回 6 个。",
    'StageResult\n  reason        natural_eos\n  output_tokens 10\n  recycled       6\n\n解码结果        \\boxed{56}',
    "跟踪逐次执行","arch-trace"],
  ["解析后再计算分数","答案协议提取 56，第一题无需补答。Evaluator 按样本键取回参考答案。两题推理共用 20 个，第二题补答再用 3 个。",
    'Prediction\n  answer_source           natural\n  final_answer.canonical  "56"\n\nScoreResult\n  reference               "56"\n  correct                 True',
    "查看独立评估","arch-evaluation"]
];

function setupSample() {
  let stage=0, clock;
  const control=$("#sample-play");
  function paint(){
    const [title,body,code,label,hash]=sampleStops[stage];
    select("[data-stop]","stop",stage);
    $("#sample-title").textContent=title;
    $("#sample-body").textContent=body;
    $("#sample-code").textContent=code;
    $("#sample-link").textContent=label;
    $("#sample-link").href="#"+hash;
    $("#sample-channel").textContent=stage===5?
      'Evaluator 按 SampleKey 关联预测与参考值 56，完成评分。':
      '参考值 56 留在 batch.references，推理流程只读取 batch.inputs。';
    $(".sample-ref").classList.toggle("joined",stage===5);
    control.innerHTML=icon(clock?"pause":"playCircle")+(clock?"暂停":stage===5?"重播":"播放流程");
    $(".sample-main").getAnimations().forEach(a=>a.cancel());
    if(!matchMedia("(prefers-reduced-motion: reduce)").matches)
      $(".sample-main").animate([{opacity:.45,transform:"translateY(3px)"},{opacity:1,transform:"none"}],{duration:240});
  }
  function stop(){
    clearInterval(clock);
    clock=null;
  }
  control.onclick=()=>{
    if(clock)stop();
    else{
      if(stage===5)stage=0;
      clock=setInterval(()=>{if(++stage===5)stop();paint()},4800);
    }
    paint();
  };
  $$("[data-stop]").forEach(b=>b.onclick=()=>{stop();stage=Number(b.dataset.stop);paint()});
  document.addEventListener("visibilitychange",()=>{if(document.hidden&&clock){stop();paint()}});
  window.addEventListener("hashchange",()=>{if(clock){stop();paint()}});
  paint();
}

function setupSchemas(){
  const rows={
    custom:["JsonlAdapter","custom-demo-v1",{id:"demo-1",problem:"What is 7 times 8?",solution:56}],
    gsm:["GSM8KAdapter","gsm8k-demo-v1",{problem_id:"demo-1",question:"What is 7 times 8?",gold_answer:"56"}],
    none:["JsonlAdapter","unlabeled-v1",{id:"demo-1",problem:"What is 7 times 8?"}]
  };
  function schema(key){
    select("[data-schema]","schema",key);
    const [name,version,row]=rows[key];
    guideCharts.update("schema",key);
    $("#row-example").textContent=JSON.stringify(row,null,2);
    $("#row-adapter").textContent=name;
    $("#row-input").textContent='TaskInput.inputs\nquestion = "'+(row.question||row.problem)+'"';
    $("#row-reference").textContent=key==="none"?"reference = None\n无标签，保留预测":'Reference.answer\n"56"';
    $("#row-key").textContent="SampleKey("+version+", test, demo-1)";
  }
  $$("[data-schema]").forEach(b=>b.onclick=()=>schema(b.dataset.schema));
  schema("custom");
}

// Measurements from ModelAdapter.render with the first example question.
// All displayed tokens are model-specific and should be recomputed for new weights.
function setupTemplates(){
  const models=[
    {name:"Qwen2.5-1.5B-Instruct",boxed:67,hash:54,eos:"151643, 151645",tail:"<|im_end|>\\n<|im_start|>assistant\\n",opened:"普通回答区"},
    {name:"DeepSeek-R1-Distill-Qwen-1.5B",boxed:43,hash:30,eos:"151643",tail:"<｜Assistant｜><think>\\n",opened:"已进入思考区"}
  ];
  function compare(key){
    select("[data-contract]","contract",key);
    guideCharts.update("model",{key,counts:models.map(m=>m[key])});
    $(".token-models").innerHTML=models.map(m=>
      '<section><b>'+m.name+'</b><div class="token-stat"><strong>'+m[key]+'</strong> 个输入 Token</div>'+
      '<div class="token-length"><div style="width:'+m[key]*100/67+'%"></div></div>'+
      '<p>模板末尾</p><code>'+esc(m.tail)+'</code><p>EOS · '+m.eos+'</p><span>'+m.opened+'</span></section>').join("");
  }
  $$("[data-contract]").forEach(b=>b.onclick=()=>compare(b.dataset.contract));
  compare("boxed");
}

function setupOutcome(){
  let state="wrong",target="56";
  function paint(){
    const missing=state==="missing";
    const answer=state==="wrong"?"54":"56";
    select("[data-outcome]","outcome",state);
    select("[data-target]","target",target);
    $("#outcome-reason").textContent=state==="correct"?"到达硬上限\n\\boxed{56}":
      missing?"自然结束 · EOS\n7 × 8 = 56":"自然结束 · EOS\n\\boxed{54}";
    $("#outcome-action").textContent=missing?"缺少方框，补答一次\n补答输出 56 · forced":
      "格式有效，直接采用\n答案 "+answer+" · natural";
    $("#outcome-score").textContent=target?
      "预测 "+answer+"，参考 "+target+"。"+(target===answer?"评分正确。":"评分错误。"):
      "保留预测 "+answer+"，该题不计入准确率分母。";
  }
  $$("[data-outcome]").forEach(b=>b.onclick=()=>{state=b.dataset.outcome;paint()});
  $$("[data-target]").forEach(b=>b.onclick=()=>{target=b.dataset.target;paint()});
  paint();
}

function setupIntegration(){
  setupSample();
  setupSchemas();
  setupTemplates();
  setupOutcome();
  setupExperiment();
  editor("csv-code","csv_demo.py",csvSource);
  $("[data-action=csvDownload]").addEventListener("click",()=>download("csv_demo.py",csvSource));
  editor("choice-code","choice_demo.py",choiceSource);
  $("[data-action=choiceDownload]").addEventListener("click",()=>download("choice_demo.py",choiceSource));
  $$("[data-preset]").forEach(a=>a.onclick=()=>{
    const custom=a.dataset.preset==="own";
    $("#exp-data").value=custom?"own":"custom";
    $("#exp-model").value=custom?"fake":"qwen";
    $("#exp-format").value="boxed";
    $("#exp-method").value=custom?"fixed":"round_robin";
    $("#exp-engine").value="cpu";
    $("#exp-data").dispatchEvent(new Event("change",{bubbles:true}));
    $('[data-part="all"]').click();
  });
}
