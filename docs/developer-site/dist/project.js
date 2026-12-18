// Paths are relative to the project root. The four checkpoints show what
// changes for each task, with the corresponding code or configuration.
function setupProjectGuide(){
  const pathsByTask={
    example:[
      ["内置样本","examples/data/custom_sample.jsonl","两道题随仓库提供，无需下载模型或数据集。"],
      ["字段映射","configs/datasets/custom.json","把 problem 映射为 question，solution 留给评分器。"],
      ["运行示例","examples/10_numeric_workflow.py","FakeBackend 生成预设答案，验证推理、补答和评分。"],
      ["核对输出","$trial/guide-baseline/","两题共消耗 23 个输出 Token。查看 predictions.jsonl 可区分直接作答和补答。"],
      ["复制基线命令","arch-experiment-demo"]],
    data:[
      ["放置文件","data/gsm8k/processed/v1/calibration.jsonl","这里展示预设数据布局。新增数据集时给它独立的名称和版本。"],
      ["登记分区","configs/datasets/gsm8k/v1.manifest.json","为每个分区记录真实文件、条数和 SHA-256。先校验整份文件，再按 limit 截取样本。"],
      ["选择字段","configs/datasets/gsm8k.json","正式配置指定 root、manifest 和 format。自定义 jsonl 在 fields 中填写适配器参数。"],
      ["交给实验","src/vbl_experiments/dataset.py","在实验方案的 dataset 字段填写配置名。数值实验要求每题有可评分标签，无标签推理可用接入实战。"],
      ["查看输入与标签分流","arch-schema-map"]],
    model:[
      ["准备权重","models/llm/Qwen2.5-1.5B-Instruct/","保留模型配置、词表、分词器、权重及所有分片与索引。"],
      ["登记模型","configs/models/qwen2.5-1.5b-instruct.json","path 从模型根目录算起，model 填配置名并省略 .json。output_protocol 选择普通文本 plain 或带起止标记的 tagged。"],
      ["核对模板","src/vbl/models/adapter.py","核对文本模型宽度、对话模板、EOS 与可用上下文。确认提示词和补答都能放下。"],
      ["指定后端","configs/backends/vllm.json","统一实验使用补丁版 vLLM。先用 Fixed 验证新模型，再为学习型方法准备匹配的预测权重。"],
      ["对比两套模型","arch-model-map"]],
    policy:[
      ["编写决策","src/vbl_policies/greedy_finish/policy.py","decide 读取上下文，返回额度操作。分数计算在 priority.py，并列裁决在 policy.py。"],
      ["按批准备","src/vbl_policies/greedy_finish/factory.py","工厂通过 feature_requirement 声明观测需求。Workflow 在请求注册后检查后端能力。GreedyFinish 只读取初始末位向量，后续复用完成分布。"],
      ["注册方法","src/vbl_policies/registry.py","登记方法 ID 和构建方式。在 configs/policies/ 放策略参数，需要训练时再配置对应预测器。"],
      ["加入对照","experiments/gsm8k/qwen2.5-1.5b-instruct/main.json","methods 列出待比较的方法。保留相同输入、采样与预算，检查触发时机和成本。"],
      ["先写一个最小策略","arch-first-policy"]],
    train:[
      ["采集轨迹","artifacts/trajectories/","scripts/collect.py 从实验级 collect.json 生成共享原始库，只含训练和验证题的输入与原始输出。"],
      ["提取特征","artifacts/features/","六种方法分别提取和缓存隐藏状态，按需在各自的 derived 目录内生成标签、补答与评分。"],
      ["保存预测器","artifacts/predictors/","scripts/train.py 用 --source-version 选择原始库，用 --version 指定权重版本。保留完整发布目录与选模报告。"],
      ["推理复用","src/vbl_experiments/runner.py","已有兼容权重时可以跳过采集和训练。仅修改平均预算可以复用同一预测器。"],
      ["查看共享轨迹和六种方法的训练流程","arch-sampling"]]
  };
  function showTask(key){
    select("[data-project]","project",key);
    const steps=pathsByTask[key], [link,anchor]=steps.at(-1);
    $("#project-path").innerHTML=steps.slice(0,-1).map(([label,path,note])=>
      '<div class="project-row"><b>'+label+'</b><div><code>'+path+'</code><p>'+note+'</p></div></div>').join("")+
      '<a href="#'+anchor+'">'+link+'</a>';
  }
  $$("[data-project]").forEach(b=>b.onclick=()=>showTask(b.dataset.project));
  showTask("example");

  const moments=[
    ["读完 Prompt","保存 h₀","初始预测","0","请求已经注册。显式 Prefill 不采样，六种学习方法用各自的预测头读取末位向量的副本。"],
    ["提交 y₁₆","补读 y₁₆","刷新 h₁₆","16","已采样的第 16 个 Token 还未作为输入处理。显式观测补读一次，更新 KV。Live 方法可以重新打分，初始预测方法沿用首轮结果。"],
    ["策略续额","取得 Permit","采样 y₁₇","17","后端用保存的 h₁₆ 做词表投影和采样。第 17 个 Token 成功提交才计入实耗，原请求复用 KV，无需重读前缀。"]
  ];
  function showMoment(step){
    select("[data-moment]","moment",String(step));
    const [a,b,c,n,note]=moments[step];
    $("#observation").innerHTML='<div class="obs-flow">'+[a,b,c].map(x=>'<b>'+x+'</b>').join("")+'</div><strong>推理实耗 · '+n+' Token</strong><p>'+note+'</p>';
  }
  $$("[data-moment]").forEach(b=>b.onclick=()=>showMoment(b.dataset.moment));
  showMoment(0);
  $("#least-command").textContent=firstPolicyCommand;
  const plans=experimentPlans;
  let key="main", scope="formal", stage="preview";
  function showPlan(){
    const fake=key==="fake", formal=scope==="formal", small=scope==="small";
    const plan=plans[key], seeds=small?plan.seeds.slice(0,1):plan.seeds;
    const count=plan.names.length*plan.budgets.length*seeds.length;
    select("[data-plan]","plan",key);
    select("[data-scope]","scope",scope);
    select("[data-stage]","stage",stage);
    $('[data-scope="formal"]').disabled=fake;
    $("#plan-require").textContent=stage==="preview"?"只解析配置并查看发布状态。无需数据、模型或 GPU。":
      (formal?"读取完整测试集":"读取开发分区")+(fake?"，Fake 后端无需 GPU。":"，需要 Qwen 权重和补丁版 vLLM 环境。"+(plan.learned?"核对 "+plan.learned+" 份 final-1 发布目录。":"")+(stage==="run"?"运行需要 GPU。":""));
    $("#plan-cells").innerHTML='<div><b>'+plan.names.length+' 种方法 × '+plan.budgets.length+' 档预算 × '+seeds.length+' 个种子</b><strong>'+count+' 个单元 · '+(count*(formal?1319:small?39:64)).toLocaleString('en-US')+' 条记录</strong></div>'+
      plan.names.map(name=>'<div><span>'+name+'</span>'+plan.budgets.map(budget=>'<div class="plan-rate"><b>'+budget+'</b>'+seeds.map(seed=>'<i title="seed '+seed+'">'+seed+'</i>').join("")+'</div>').join("")+'</div>').join("");
    const preview=stage==="preview";
    const run=(preview?"python3":".venv/bin/python")+' scripts/run.py --config "$cfg" --budgets '+plan.budgets.join(" ")+(plan.selected.length?" --methods "+plan.selected.join(" "):"")+(formal?" --formal":small?" --limit 39":"");
    const cmd=["export PYTHONPATH="+(fake||preview?"src":".deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0")];
    if(!preview)cmd.push("export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1");
    cmd.push("cfg=experiments/gsm8k/qwen2.5-1.5b-instruct/"+plan.config);
    if(stage==="run"){
      if(formal)cmd.push('out="results/experiments/'+key+'-$(date +%Y%m%d-%H%M%S)"');
      else cmd.push('trial=$(mktemp -d /tmp/vbl-guide.XXXXXXXX) || exit 1','out="$trial/'+key+'"');
      cmd.push(run+' --check &&',run+' --output "$out"');
    }else cmd.push(run+(preview?" --preview":" --check"));
    $("#plan-command").textContent=cmd.join("\n");
    $("#plan-note").textContent=(formal?"正式测试禁止截断，Fixed 只能等额分配。":small?"39 题仅用首个种子，分成 32 和 7 两批。":"开发集取 calibration.jsonl 前 64 题，分成两个满批。")+(stage==="run"?"检查通过后执行，结果写入 $out。":"此命令不生成预测。");
  }
  $$("[data-plan]").forEach(b=>b.onclick=()=>{key=b.dataset.plan;if(key==="fake"&&scope==="formal")scope="small";showPlan()});
  $$("[data-scope]").forEach(b=>b.onclick=()=>{scope=b.dataset.scope;showPlan()});
  $$("[data-stage]").forEach(b=>b.onclick=()=>{stage=b.dataset.stage;showPlan()});
  showPlan();
  const profiles={
    qwen:{id:"qwen2.5-1.5b-instruct",raw:1024,training:512,cap:512,context:2048,interval:16,protocol:"plain"},
    deepseek:{id:"deepseek-r1-distill-qwen-1.5b",raw:3072,training:2048,cap:1536,context:4096,interval:32,protocol:"tagged"}
  };
  function showProfile(key){
    const m=profiles[key];
    select("[data-model-profile]","modelProfile",key);
    $("#model-profile").innerHTML='<div class="obs-flow"><b>原始采集<br>'+m.raw+'</b><b>训练覆盖<br>'+m.training+'</b><b>在线单题<br>'+m.cap+'</b></div>'+
      '<p>上下文 '+m.context+' Token · 预测间隔 '+m.interval+' Token · 输出协议 '+m.protocol+'</p>'+
      '<p>配置入口 <code>experiments/gsm8k/'+m.id+'/base.json</code></p>';
    $("#model-preview").textContent='PYTHONPATH=src python3 scripts/run.py --config experiments/gsm8k/'+m.id+'/main.json --methods fixed --budgets 96 --preview';
  }
  $$("[data-model-profile]").forEach(b=>b.onclick=()=>showProfile(b.dataset.modelProfile));
  showProfile("qwen");
  setupSampling();
}

