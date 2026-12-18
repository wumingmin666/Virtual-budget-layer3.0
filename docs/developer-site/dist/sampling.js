// Data is bundled by sync_examples.py. The browser never opens training files.
function setupSampling() {
  const raw = rawSampling;
  const keys = Object.keys(raw.methods);
  const fmt = value => value.toLocaleString("en-US");
  const questions = raw.splits.train + raw.splits.validation;
  const total = questions * raw.samples_per_question;
  const privateSteps = {
    greedy_finish: ["输入末位向量", "完成长度分布", "按 NLL 选模", "从同题多条输出的长度和 EOS 构造完成分布软标签。无需补答。"],
    knapsack_finish: ["输入末位向量", "完成长度分布", "按 Brier 选模", "独立提取特征、计算软标签。即使输入和 GreedyFinish 相同，也不读取它的缓存。无需补答。"],
    greedy_gain: ["输入末位向量", "固定预算端点", "配对评分", "在预设的绝对长度处检查答案。已有可解析答案时直接评分，否则按需补答。"],
    live_finish: ["开放前缀状态", "剩余长度与 EOS", "完成概率", "沿轨迹提取各位置的 BF16 向量，用剩余长度与 EOS 监督完成分布。无需补答。"],
    live_correct: ["开放前缀状态", "自然答案合规性", "条件正确率", "只标注自然结束的答案。截尾时保留未知，格式无效时不监督条件正确性。无需补答。"],
    live_gain: ["开放前缀状态", "相对预算端点", "配对评分与掩码", "从当前前缀向后取端点，按需补答。同题空前缀只处理一次，EOS 后沿用终点结果。与 GreedyGain 分别计费。"]
  };
  $("#raw-version").textContent = "共享只读库 · " + raw.version;
  $("#raw-size").textContent = fmt(questions)+" 题 × "+raw.samples_per_question+" 次 = "+fmt(total)+" 条轨迹";
  $("#raw-settings").textContent = "温度 "+raw.sampling.temperature+"  /  top-p "+raw.sampling.top_p+"  /  根种子 "+raw.seed+"  /  上限\u00a0"+raw.hard_cap;
  $("#raw-cost").textContent = "六种方法各自采集同样规模的数据需要 "+fmt(total*keys.length)+" 条基础轨迹。共享以后只生成 "+fmt(total)+" 条，减少约 "+(100-100/keys.length).toFixed(1)+"%。实际 GPU 时间还取决于各方法的特征提取、补答和训练。";
  const join = " \\\n  ";
  const train = id => '"$py" scripts/train.py --config "$x/train/'+id+'.json"'+join+'--source-version raw-trial --artifact-root "$art"';
  function choose(id) {
    const m = raw.methods[id];
    select("[data-raw-method]", "rawMethod", id);
    const [features,labels,target,note] = privateSteps[id];
    $("#raw-private").innerHTML =
      '<b>'+m.name+' · 独立训练数据</b><div class="obs-flow"><b>'+features+'</b><b>'+labels+'</b><b>'+target+'</b></div>'+
      '<p>'+note+'</p><p>默认从 '+m.source+' 每题取前 '+m.draws_per_question+' 条，每条最多 '+m.hard_cap+' 个 Token。权重发布到</p>'+
      '<code>artifacts/predictors/'+raw.experiment.slice("experiments/".length)+'/'+id+'/'+m.version+'/</code>'+
      '<a href="#arch-collect">查看 '+m.name+' 试训命令</a>';
    $("#raw-train").textContent = train(id)+" --prepare-only &&\n"+train(id)+" --version trial1";
  }
  for (const key of keys) {
    const button = document.createElement("button");
    button.dataset.rawMethod = key;
    button.textContent = raw.methods[key].name;
    button.onclick = () => choose(key);
    $("#raw-methods").append(button);
  }
  choose(keys[0]);

  const collect = '"$py" scripts/collect.py --config "$x/collect.json" --version raw-trial'+join+'--smoke 12 7 --artifact-root "$art"';
  $("#raw-check").textContent = [
    'py=.venv/bin/python', 'x='+raw.experiment,
    'trial=$(mktemp -d /tmp/vbl-trial.XXXXXXXX) || exit 1', 'art="$trial/artifacts"',
    'export PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0',
    'export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0',
    collect+" --check"
  ].join("\n");
  const draws = $("#raw-draws"), cap = $("#raw-cap");
  draws.max = raw.samples_per_question;
  cap.max = raw.hard_cap;
  cap.value = 128;
  const cases = [[80,true],[128,true],[180,true],[raw.hard_cap,false]];
  $("#raw-bars").innerHTML = cases.map(([length,eos]) =>
    '<div><span>'+length+(eos?" EOS":" 截尾")+'</span><div class="raw-track"><i style="width:'+length/raw.hard_cap*100+'%"></i><b></b></div><strong></strong></div>'
  ).join("");
  function project() {
    const n = +draws.value, h = +cap.value;
    $("#raw-n").textContent = n+" / "+draws.max;
    $("#raw-h").textContent = h+" Token";
    $$("#raw-bars>div").forEach((row,i) => {
      const [length,eos] = cases[i], visible = Math.min(length,h);
      $("b",row).style.width = visible/raw.hard_cap*100+"%";
      $("strong",row).textContent = visible+(eos && length <= h?" EOS":" 截尾");
    });
    $("#raw-visible").textContent = "完整库可读取 "+fmt(questions*n)+" 条，试采库可读取 "+19*n+" 条。原始记录保持不变。";
    $("#raw-collect").textContent = collect+' &&\n"$py" examples/14_shared_trajectories.py'+join+
      '"$art/trajectories/'+raw.experiment.slice("experiments/".length)+'/raw-trial" --draws '+n+' --cap '+h;
  }
  draws.oninput = cap.oninput = project;
  project();
}

