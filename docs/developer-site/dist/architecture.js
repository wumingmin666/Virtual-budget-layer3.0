// Each chapter and subheading has a stable URL. The search index uses the
// visible article text so the descriptions stay in sync with the documentation.
function setupArchitecture() {
  const topics = $$(".arch-topic");
  const links = $$(".arch-toc a");
  const selector = $("#arch-select");
  for(const link of links)selector.add(new Option(link.textContent,link.hash));
  selector.onchange=()=>{location.hash=selector.value};
  const index = [];
  const ledger = $(".ledger");
  ledger.id = "arch-ledger";
  for (const [i, topic] of topics.entries()) {
    const label = links[i].textContent;
    let item = [label+" · "+$("h3",topic).textContent, "架构设计", topic.dataset.topic, ""];
    index.push(item);
    for (const child of topic.children) {
      if (child.matches("h4,.ledger")) {
        const title = child.matches("h4") ? child.textContent : "动手试一笔预算交易";
        item = [title, label, child.id, ""];
        index.push(item);
      }
      item[3] += " " + child.textContent;
    }
  }
  const replay = setupTrace();
  for (const chart of $$("figure[data-chart]")) {
    const title=chart.getAttribute("aria-label");
    index.push([title,"架构图",chart.id,"架构图 "+title+" "+$("h3",chart.closest(".arch-topic")).textContent]);
  }
  editor("trace-code","trace_example.py",walkthrough.source);
  function activate(i) {
    selector.value=links[i].hash;
    topics.forEach((article,n)=>{
      article.hidden=n!==i;
      if(n===i) links[n].setAttribute("aria-current","page");
      else links[n].removeAttribute("aria-current");
    });
    const previous=links[i-1], next=links[i+1];
    $(".reading-nav").innerHTML =
      (previous?'<a href="'+previous.hash+'"><small>上一节</small>'+previous.textContent+'</a>':'')+
      '<a href="'+(next?.hash||"#integration")+'"><small>'+(next?"下一节":"开始实践")+'</small>'+
      (next?.textContent||"接入实战")+'</a>';
    const aside=$(".arch-toc"), link=links[i];
    if(link.offsetTop<aside.scrollTop||link.offsetTop+link.offsetHeight>aside.scrollTop+aside.clientHeight)
      aside.scrollTop=Math.max(0,link.offsetTop-aside.clientHeight/2);
  }
  activate(0);
  function navigate(target) {
    replay.stop();
    if (!target || !target.closest("#architecture")) return false;
    const topic=target.id==="architecture"?topics[0]:target.closest(".arch-topic");
    const i=topics.indexOf(topic);
    if(i<0)return false;
    activate(i);
    if(ledger.contains(target))ledger.open=true;
    const dest=target===topic?$(".arch-reader"):target;
    dest.scrollIntoView({block:"start"});
    return true;
  }
  return {index,navigate};
}

// End event, active module, brief heading and explanation for each checkpoint.
// Numbers in the ledger are derived from the recorded events below.
const milestones = [
  [3,0,"建池","两条请求均已注册","Runtime 把总额 8 放进池里。A 和 B 各自的硬上限为 10，初始余额都是 0。现在还没有任何输出。"],
  [5,1,"发放","把 2 个额度发给 A","Policy 选中先注册的 A。Runner 提交 Grant，池里只剩 6 个可自由分配，A 获得 2 个余额。已消耗仍是 0。"],
  [6,2,"预留","先扣住 A 的一个额度","后端调用 reserve。A 的余额从 2 变为 1，在途从 0 变为 1。这个额度暂时不能回收，也还没有计费。"],
  [7,3,"结算","接受第一个 Token","FakeBackend 提交 Token ID 100。Gate 把在途的 1 转到已消耗，A 还可以继续生成 1 个。"],
  [9,2,"","最后一份余额正在使用","A 的余额已为 0，但第二个许可尚未结清。此刻的状态是 budget_draining。先等后端确认是否真的产生了输出。"],
  [11,3,"等待","A 等待下一轮授权","第二个 Token 已接受，A 的在途清零。它仍是开放请求，后端保留原有状态，下一次授权即可续跑。"],
  [19,1,"","轮到 B，输出两个 Token","B 从未获得过额度，优先于刚用完额度的 A。本步合并了 B 的发放以及两次预留和结算，池里还剩 4 个。"],
  [21,1,"续跑","A 在原请求上继续","B 刚用完一轮，A 等待更久。A 再拿到 2 个额度，先前生成的两个 Token 仍在，后端无需重新提交 A。"],
  [25,3,"归还","A 自然结束，退回 1 个","A 只需再生成 1 个。后端提交 ID 102 并报告自然结束。账本把 A 剩余的 1 个退回池里，可分配量从 2 变为 3。"],
  [33,3,"","B 再用掉两个","只剩 B 仍然开放。它又拿到一轮额度并输出 2 个，累计输出 4 个。池中还有最后 1 个未分配。"],
  [35,1,"","剩余 1 个也能发放","时间片 2 是上限。池中仅剩 1 个，策略把它发给 B。未分配已经归零，但实际消耗只有 7，池还没有耗尽。"],
  [39,3,"","第八个 Token 完成结算","B 用完最后一个额度。现在已消耗等于总预算，且没有在途许可。B 还没自然结束，它暂时处于等待状态。"],
  [42,0,"结束","Runner 结束仍然开放的 B","Runner 看到池预算耗尽，结束 B 并清理资源。A 自然结束，B 因池预算停止。两个请求各自只做了一次 Prefill。"]
];

function traceFrames(events) {
  const accounts={};
  let free=0, previous=0;
  return milestones.map(([end])=>{
    const group=events.slice(previous,end);
    previous=end;
    for(const {kind,qid,data} of group){
      if(kind==="pool_created") free=data.total_budget;
      if(kind==="query_added") accounts[qid]={remaining:0,in_flight:0,consumed:0,status:"waiting_budget"};
      if(kind==="plan_applied") {
        for(const op of data.operations){
          if(op.kind!=="Grant")throw new Error("Unexpected operation in RoundRobin trace");
          accounts[op.query_id].remaining+=op.amount;
          free-=op.amount;
        }
      }
      if(kind==="permit_reserved"||kind==="tokens_committed"||kind==="execution_state"){
        const {remaining,in_flight,consumed,status}=data;
        accounts[qid]={remaining,in_flight,consumed,status:status||(in_flight?"running":"ready")};
      }
      if(kind==="query_terminal"){
        free+=data.recycled;
        accounts[qid].remaining=0;
        accounts[qid].status="terminal";
      }
    }
    const {A,B}=accounts;
    const used=A.consumed+B.consumed;
    if(used+free+A.remaining+B.remaining+A.in_flight+B.in_flight!==8)
      throw new Error("Budget mismatch in recorded walkthrough");
    return {group,free,used,A:{...A},B:{...B}};
  });
}

function eventRows(events) {
  return events.map(({seq,kind,qid,data,version})=>{
    const op=data.operations?.[0];
    const detail=op?"Grant("+op.query_id+", "+op.amount+")":
      data.status||data.reason||(data.token_ids?"token_ids = ["+data.token_ids.join(", ")+"]":
      data.authorized?"authorized = 1":data.hard_cap?"hard_cap = "+data.hard_cap:"total_budget = "+data.total_budget);
    return '<div class="event-row"><small>#'+seq+' · v'+version+'</small><code>'+kind+
      (qid?" · "+qid:"")+'</code><span>'+detail+(data.recycled!=null?" · recycled = "+data.recycled:"")+'</span></div>';
  }).join("");
}

function setupTrace() {
  const frames=traceFrames(walkthrough.events);
  const stages=["注册与结束","控制计划","预留许可","结算输出"];
  const locations = [
    "src/vbl/runtime.py · VBLRuntime.add_query",
    "src/vbl/control/runner.py · Runner._plan",
    "src/vbl/core/gate.py · reserve",
    "src/vbl/core/gate.py · settle",
    "src/vbl/core/lifecycle.py · Account.snapshot",
    "src/vbl/core/ledger.py · Pool.transition",
    "src/vbl_policies/common/scheduling.py · ServiceOrder.rank",
    "src/vbl_policies/round_robin/policy.py · RoundRobinPolicy.decide",
    "src/vbl/core/ledger.py · Pool.finalize",
    "src/vbl/backends/fake.py · FakeBackend.step",
    "src/vbl_policies/common/scheduling.py · grants",
    "src/vbl/types.py · PoolSnapshot.exhausted",
    "src/vbl/control/runner.py · Runner._step"
  ];
  const statusNames={waiting_budget:"等待额度",ready:"就绪",running:"在途",budget_draining:"余额结算中",terminal:"已终止"};
  let position=0, timer=null;
  const root=$("#trace-player");
  const play=$("[data-trace=play]");
  $("#arch-event-sample").innerHTML=eventRows(walkthrough.events.slice(19,25));
  $(".trace-jumps").innerHTML=milestones.map((m,i)=>m[2]?'<button data-jump="'+i+'">'+m[2]+'</button>':"").join("");
  $(".trace-stages").innerHTML=stages.map(s=>'<span>'+s+'</span>').join("");
  function controls(){
    const done=position===frames.length-1;
    play.innerHTML=icon(timer?"pause":"play")+(timer?"暂停":done?"重播":"播放");
    $("[data-trace=prev]").disabled=position===0;
    $("[data-trace=next]").disabled=done;
  }
  function show(i){
    position=i;
    const [,stage,,title,body]=milestones[i];
    const {group,free,used,A,B}=frames[i];
    select("[data-jump]","jump",i);
    $$(".trace-stages span").forEach((s,n)=>s.classList.toggle("lit",n===stage));
    $("#trace-free").textContent=free;
    $("#trace-used").textContent=used;
    let cells="";
    for(const [name,account] of [["A",A],["B",B]]){
      for(const key of ["consumed","in_flight","remaining"])
        cells+=('<span class="owner-'+name+' '+key+'">'+name+'</span>').repeat(account[key]);
    }
    $(".trace-blocks").innerHTML=cells+"<span></span>".repeat(free);
    $(".trace-accounts tbody").innerHTML=[A,B].map((q,n)=>'<tr><th>'+(n?"B":"A")+'</th><td>'+q.remaining+'</td><td>'+q.in_flight+'</td><td>'+q.consumed+'</td><td>'+statusNames[q.status]+'</td></tr>').join("");
    $(".trace-explain").innerHTML='<strong>'+title+'</strong><p>'+body+'</p>';
    $("#trace-function").textContent=locations[i];
    $("#trace-pos").textContent=(i+1)+" / "+frames.length;
    $("#trace-range").textContent="#"+group[0].seq+(group.length>1?" – #"+group.at(-1).seq:"");
    $("#trace-stream").innerHTML=eventRows(group);
    controls();
  }
  function stop(){
    clearInterval(timer);
    timer=null;
    controls();
  }
  root.addEventListener("click",e=>{
    const b=e.target.closest("button");
    if(!b)return;
    const {jump,trace}=b.dataset;
    const playing=timer!==null;
    stop();
    if(jump!==undefined)show(Number(jump));
    if(trace==="next")show(position+1);
    if(trace==="prev")show(position-1);
    if(trace==="play"&&!playing){
      if(position===frames.length-1)show(0);
      timer=setInterval(()=>{
        show(position+1);
        if(position===frames.length-1)stop();
      },4700);
      controls();
    }
  });
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
  show(0);
  return {stop};
}
