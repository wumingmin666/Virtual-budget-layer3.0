"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const paths = {
  search:'<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5 5"/>',
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  moon:'<path d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z"/>',
  menu:'<path d="M3 6h18M3 12h18M3 18h18"/>',
  terminal:'<path d="m4 5 7 7-7 7m9-1h7"/>',
  playCircle:'<circle cx="12" cy="12" r="9.25"/><path d="M10 8.5v7l5.5-3.5Z" stroke-width="1.5" fill="currentColor"/>',
  play:'<path d="M6 4v16l14-8Z" fill="currentColor"/>',
  pause:'<path d="M8 5v14M16 5v14" stroke-width="4"/>',
  step:'<path d="M5 5v14l11-7Z" fill="currentColor"/><path d="M19 5v14"/>',
  reset:'<path d="M4 4v6h6M4.1 10A8 8 0 1 1 5 16"/>',
  pulse:'<path d="M1 12h5l4-10 5 20 3-10h5"/>',
  layers:'<path d="m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  code:'<path d="m7 6-5 6 5 6m10-12 5 6-5 6M14 3l-4 18"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/>',
  database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0"/>',
  copy:'<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2"/>',
  expand:'<path d="M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  info:'<circle cx="12" cy="12" r="9"/><path d="M12 16v-4m0-4h.01"/>',
  book:'<path d="M12 5v16c-2-2-7-3-10-2V3c4-1 8 0 10 2 2-2 6-3 10-2v16c-3-1-8 0-10 2"/>',
  workflow:'<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="14" width="7" height="7" rx="2"/><path d="M6 10v5q0 3 3 3h5"/>',
  branch:'<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M6 9v6m12-6q0 4-4 4H9q-3 0-3 2"/>',
  chip:'<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/>',
  chevron:'<path d="m6 9 6 6 6-6"/>',
  calculator:'<rect x="4" y="2" width="16" height="20" rx="2"/><path d="M8 6h8M8 11h.1m4 0h.1m4 0h.1M8 15h.1m4 0h.1m4 0v3M8 18h.1m4 0h.1"/>',
};
function icon(name) {
  return '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+paths[name]+'</svg>';
}
$$("[data-icon]").forEach(el => el.outerHTML = icon(el.dataset.icon));
const esc = s => s.replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
function select(group, attr, value) {
  $$(group).forEach(el=>el.setAttribute("aria-pressed",String(el.dataset[attr]===String(value))));
}

// Code panes share the same source for display, copy and download.
const codeFiles = new Map();
function highlight(code) {
  const pattern = /("[^"\n]*"|'[^'\n]*'|#[^\n]*|\b(?:class|def|if|return|for|from|import|in|as|with|is|and|or|not|lambda|assert)\b|\b\d+\b|\b[A-Za-z_]\w*(?=\()|\b[A-Z]\w*)/g;
  return code.split("\n").map(line=>'<span class="line">'+esc(line).replace(pattern, (s,_,idx,src)=>{
    const type = /^["']/.test(s) ? "str" : s.startsWith("#") ? "comment" :
      /^\d/.test(s) ? "number" : /^[A-Z]/.test(s) ? "class" : src[idx+s.length]==="(" ? "fn" : "kw";
    return '<span class="tok-'+type+'">'+s+'</span>';
  })+'</span>').join("\n");
}
function actionBtn(action, name, label) {
  return '<button class="plain" data-action="'+action+'" title="'+label+'" aria-label="'+label+'">'+icon(name)+'</button>';
}
function editor(id, name, code) {
  const el = document.getElementById(id);
  codeFiles.set(id,{name,code});
  el.innerHTML = '<div class="filebar">'+icon("code")+'<span>'+name+'</span>'+
    actionBtn("copy","copy","复制代码")+
    (id==="full-code"?actionBtn("close","close","关闭代码"):actionBtn("expand","expand","展开完整代码"))+
    '</div><pre tabindex="0" aria-label="Python 示例"><code>'+highlight(code)+'</code></pre>';
}
function download(name, code) {
  const url=URL.createObjectURL(new Blob([code.endsWith("\n")?code:code+"\n"],{type:"text/plain"}));
  const link = document.createElement("a");
  link.href=url;
  link.download=name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
let toastTimer;
async function copyCode(code) {
  let ok=false;
  try {
    await navigator.clipboard.writeText(code);
    ok=true;
  } catch {
    const box=document.createElement("textarea");
    box.value=code;
    box.style.cssText="position:fixed;left:-9999px";
    ($("dialog[open]")||document.body).append(box);
    box.select();
    try { ok=document.execCommand("copy"); } catch {}
    box.remove();
  }
  const toast=$("#toast");
  ($("dialog[open]")||document.body).append(toast);
  toast.textContent=ok?"已复制到剪贴板":"复制失败，请手动选择代码";
  toast.hidden=false;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>toast.hidden=true,1800);
}

// Replay recorded, fully settled ledger boundaries. No model runs in the browser.
let method="round_robin", lengthA=50, frame=8, timer=null;
const timeline=()=>traces[method][lengthA];
function description(a,b,ra,rb,free) {
  const fixed=method==="fixed";
  const diff=Math.max(0,128-lengthA);
  if(frame===0) return fixed?"Fixed 在开局一次均分预算，A、B 各获 128 个 Token。":"RoundRobin 每次最多给每条请求 16 个 Token，同时服务两条请求。";
  if(frame===timeline().length-1) {
    if (!diff) return "两个请求都需要超过 128 个 Token。两种策略各让 A 和 B 输出 128 个，池预算耗尽。";
    return fixed ? "B 用完固定配额后停止。A 退回的 "+free+" 个 Token 留在池里，不会再次分配。" :
      "B 共输出 "+b+" 个 Token，比 Fixed 多 "+diff+" 个。预算池的 256 个 Token 已全部用完。";
  }
  if(a===lengthA && timeline()[frame-1][0]<a) {
    const back= fixed?128-a:Math.ceil(a/16)*16-a;
    return "A 自然结束，"+(back?"把本次额度中未使用的 "+back+" 个 Token 退回池里。":"恰好用完本轮额度，无需退回。");
  }
  if(a===lengthA) return fixed ? "A 已结束。B 继续使用自己的配额，剩余 "+rb+" 个 Token。" :
    "A 已结束，后续额度都给 B。B 已输出 "+b+" 个 Token，始终沿用原请求。";
  return fixed ? "两条请求各输出 "+a+" 个 Token，固定配额各剩 "+ra+" 个。" :
    "两条请求各输出 "+a+" 个 Token。下轮将从未分配额度中继续发放。";
}
function paint() {
  const list=timeline(), last=list.length-1;
  const [a,b,ra,rb,free]=list[frame];
  const done=frame===last;
  $("#spent").textContent=a+b;
  $("#free").textContent=free;
  $("#reserved").textContent=ra+rb;
  $("#pool-meter").setAttribute("aria-valuenow",a+b);
  for (const [id,n] of [["a",a],["b",b]]) {
    $(".pool-"+id).style.width=(n/256*100)+"%";
    $(".query."+id+" .track div").style.width=(n/256*100)+"%";
    $("#count-"+id).textContent=n;
    $("#status-"+id).textContent=id==="a"&&a===lengthA?"已完成":done?"额度耗尽":frame?"生成中":"待分配";
  }
  $("#event").textContent=description(a,b,ra,rb,free);
  $("#scrubber").max=last;
  $("#scrubber").value=frame;
  $("#scrubber").style.setProperty("--progress",frame/last*100+"%");
  $("#frame").textContent=frame+" / "+last;
  $(".play").innerHTML=icon(timer?"pause":done?"reset":"play");
  $(".play").setAttribute("aria-label",timer?"暂停":done?"重播":"播放");
  $(".play").title=$(".play").getAttribute("aria-label");
  $('[data-action="step"]').disabled=done;
}
function pause() {
  clearInterval(timer);
  timer=null;
}
function play(restart=false) {
  pause();
  if(restart||frame===timeline().length-1) frame=0;
  timer=setInterval(()=>{
    frame++;
    if(frame===timeline().length-1) pause();
    paint();
  },1050);
  paint();
}
function seek(n) {
  pause();
  frame=n;
  paint();
}
function changeDemo() {
  select("[data-method]","method",method);
  editor("sim-code",method+".py",demoSource(method,lengthA));
  play(true);
}
$("#length").onchange=e=>{lengthA=Number(e.target.value);changeDemo()};
$("#scrubber").oninput=e=>seek(Number(e.target.value));
document.addEventListener("visibilitychange",()=>{if(document.hidden&&timer)seek(frame)});
editor("sim-code",method+".py",demoSource(method,lengthA));
select("[data-method]","method",method);
paint();

// Independent practice ledger in the transaction chapter.
setupProjectGuide();
guideCharts.setup();
const architecture = setupArchitecture();
setupIntegration();
let balance=0, flying=0, consumed=0;
const ops = {
  Grant:()=>{balance+=4;return "从池中划出 4 个 Token，作为 A 的可用余额。"},
  reserve:()=>{balance--;flying=1;return "已预留一个输出许可。结清之前，不能为同一请求再申请许可。"},
  settle:()=>{flying=0;consumed++;return "后端接受一个输出，1 个在途 Token 转为已消耗。"},
  refund:()=>{flying=0;balance++;return "确认没有产生输出，许可退回 A 的余额。"},
  Reclaim:()=>{balance=0;return "把 A 的全部未使用余额收回池里，在途额度保持不变。"},
  reset:()=>{balance=flying=consumed=0;return "先用 Grant 向 A 发放 4 个 Token。"}
};
$(".ledger-actions").innerHTML=Object.keys(ops).map(op=>
  '<button data-op="'+op+'">'+(op==="reset"?"重置":op==="Grant"?"Grant(A, 4)":op)+'</button>').join("");
function account(op) {
  $("#ledger-note").textContent=ops[op]();
  const free=10-balance-flying-consumed;
  const disabled={Grant:free<4,reserve:!balance||flying,settle:!flying,refund:!flying,Reclaim:!balance};
  $$(".ledger-actions button").forEach(b=>b.disabled=!!disabled[b.dataset.op]);
  guideCharts.update("ledger",{values:[free,balance,flying,consumed],op});
}
account("reset");

// Development recipes and searchable reference.
let lessonIndex=0;
$(".lessons").innerHTML=lessons.map((item,i)=>'<button data-lesson="'+i+'">'+item.tab+'</button>').join("");
function setLesson(i) {
  lessonIndex=i;
  select(".lessons button","lesson",i);
  const l=lessons[i];
  $("#lesson").innerHTML='<h3>'+l.title+'</h3><p>'+l.summary+'</p><ul>'+
    l.points.map(p=>'<li>'+p+'</li>').join("")+'</ul><h4>在项目根目录运行</h4><div class="command"><code>'+esc(l.command)+'</code>'+
    actionBtn("command","copy","复制命令")+'</div><h4>预期输出</h4><pre>'+l.output+'</pre>'+
    '<button class="button" data-action="download">下载 '+l.file+'</button>';
  editor("guide-code",l.file,l.code);
}
setLesson(0);
const filterNames={none:"无预测",initial:"开局预测",live:"逐轮预测"};
$(".policy-list").innerHTML=methods.map(([name,title,id,type,body])=>{
  const options=id==="round_robin"?", quantum=16, capacity=2":"";
  const code=type==="none"?'from vbl_policies import build_factory\n\nfactory = build_factory("'+id+'"'+options+')':
    'PYTHONPATH=.deps/vllm:src VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_FLASHINFER_SAMPLER=0 .venv/bin/python scripts/run.py --budgets 128 192 --check --config experiments/gsm8k/qwen2.5-1.5b-instruct/main.json --methods '+id;
  return '<details id="method-'+id+'" data-category="'+type+'"><summary><b>'+name+'</b><span>'+title+'</span><code>'+id+'</code><small>'+filterNames[type]+'</small>'+icon("chevron")+'</summary>'+
    '<div class="policy-detail"><p>'+body+'</p><div class="command"><code>'+code+'</code>'+actionBtn("snippet","copy","复制接入代码")+'</div>'+
    (type==="none"?'<a href="#demo" data-run="'+id+'">播放该策略的调度过程</a>':'<p>检查前请准备开发集、模型及 <code>artifacts/predictors/gsm8k/qwen2.5-1.5b-instruct/'+id+'/'+"final-1"+'/</code> 中匹配的清单和权重。<a href="#arch-predictor">了解预测器版本</a></p>')+'</div></details>';
}).join("");
function filter(value) {
  select("[data-filter]","filter",value);
  $$("[data-category]").forEach(item=>item.hidden=value!=="all"&&item.dataset.category!==value);
}
$("#api-list").innerHTML=references.map(([name,title,path,entries],i)=>
  '<details id="api-'+i+'"><summary><b>'+name+'</b><span>'+title+'</span>'+icon("chevron")+'</summary><div class="api-body">'+
  entries.map(([sig,desc])=>'<code>'+esc(sig)+'</code><p>'+desc+'</p>').join("")+'<code class="path">'+path+'</code></div></details>').join("");

const index=[
  ["接入实战 · 生成完整 Python 脚本","开发示例","integration","模型 数据集 JSONL 映射 后端 任务 实验 生成下载 Transformers vLLM"],
  ["预算调度演示","交互演示","demo","Token 调度 动画 Fixed RoundRobin"],
  ...architecture.index,
  ...lessons.map((l,i)=>[l.tab+" · "+l.title,"算法开发","develop",JSON.stringify(l),"lesson",i]),
  ...methods.map(m=>[m[0]+" · "+m[1],"策略库","method-"+m[2],m.join(" ")]),
  ...references.map((r,i)=>[r[0]+" · "+r[1],"API 参考","api-"+i,JSON.stringify(r)])
];
function search() {
  const query=$("#search-input").value.trim().toLowerCase();
  const hits=index.filter(r=>(r[0]+r[1]+r[3]).toLowerCase().includes(query))
    .sort((a,b)=>Number(b[0].toLowerCase().includes(query))-Number(a[0].toLowerCase().includes(query)));
  $("#results").innerHTML=hits.map(r=>'<a href="#'+r[2]+'" data-hit="'+index.indexOf(r)+'"><span>'+r[0]+'</span><small>'+r[1]+'</small></a>').join("")||"<p>没有匹配项，请尝试其他关键词。</p>";
  $("#results").scrollTop=0;
}
function openSearch() {
  $("#search-input").value="";
  search();
  $("#search-dialog").showModal();
  $("#search-input").focus();
}
$("#search-input").oninput=search;
function route() {
  const target=document.getElementById(location.hash.slice(1));
  if(architecture.navigate(target))return;
  if(target?.tagName==="DETAILS") {
    if(target.dataset.category)filter("all");
    target.open=true;
    target.scrollIntoView();
  }
}
window.addEventListener("hashchange",route);
route();
function menu(open) {
  $(".menu").setAttribute("aria-expanded",String(open));
  $(".menu").setAttribute("aria-label",open?"关闭导航":"展开导航");
  $("#nav").classList.toggle("open",open);
}
function theme() {
  const dark=document.documentElement.dataset.theme==="dark";
  $(".theme").innerHTML=icon(dark?"moon":"sun");
  $(".theme").setAttribute("aria-label",dark?"切换浅色模式":"切换深色模式");
}
theme();
if(!/Mac|iPad|iPhone/.test(navigator.platform)) $("kbd").textContent="Ctrl K";
const actions={
  theme:()=>{
    const root=document.documentElement;
    root.dataset.theme=root.dataset.theme==="dark"?"light":"dark";
    try { localStorage.setItem("vbl-theme",root.dataset.theme); } catch {}
    theme();
  },
  menu:()=>menu(!$("#nav").classList.contains("open")),
  close:()=>$("dialog[open]")?.close(),
  search:openSearch,
  watch:()=>play(true),
  play:()=>timer?seek(frame):play(),
  step:()=>seek(Math.min(frame+1,timeline().length-1)),
  reset:()=>seek(0),
  download:()=>download(lessons[lessonIndex].file,lessons[lessonIndex].code),
  traceDownload:()=>download("trace_example.py",walkthrough.source),
  command:()=>copyCode(lessons[lessonIndex].command),
  snippet:b=>copyCode($("code",b.parentElement).textContent),
  copy:b=>copyCode(codeFiles.get(b.closest(".editor").id).code),
  expand:b=>{
    const {name,code}=codeFiles.get(b.closest(".editor").id);
    editor("full-code",name,code);
    $("#code-dialog").showModal();
  }
};
document.addEventListener("click",e=>{
  const b=e.target.closest("button,a");
  if(!b?.classList.contains("menu"))menu(false);
  if(e.target.tagName==="DIALOG") {
    const r=e.target.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();
  }
  if(!b)return;
  const d=b.dataset;
  if(d.action && Object.hasOwn(actions,d.action))actions[d.action](b);
  if(d.lesson)setLesson(+d.lesson);
  if(d.op)account(d.op);
  if(d.filter)filter(d.filter);
  if(d.method||d.run){method=d.method||d.run;changeDemo()}
  if(d.hit){
    const [,,id,,type,value]=index[d.hit];
    actions.close();
    if(type==="lesson")setLesson(value);
    if(id.startsWith("method-"))filter("all");
    if(location.hash==="#"+id)route();
  }
});
document.addEventListener("keydown",e=>{
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){
    e.preventDefault();
    actions.close();
    openSearch();
  } else if(e.key==="Escape")menu(false);
  else if($("#search-dialog").open) {
    const hits=$$("#results a");
    const n=hits.indexOf(document.activeElement);
    if(e.key==="Enter"&&n===-1&&document.activeElement===$("#search-input")){e.preventDefault();hits[0]?.click()}
    if(e.key==="ArrowDown"||e.key==="ArrowUp"){
      e.preventDefault();
      (e.key==="ArrowDown"?hits[Math.min(n+1,hits.length-1)]:hits[n-1])?.focus();
      if(e.key==="ArrowUp"&&n<=0)$("#search-input").focus();
    }
  }
});
const links=$$("#nav a");
function markSection() {
  const current=links.filter(a=>$(a.hash==="#develop"?"#demo":a.hash).getBoundingClientRect().top<=130).at(-1)||links[0];
  for(const a of links){
    a.classList.toggle("current",a===current);
    if(a===current)a.setAttribute("aria-current","location");else a.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll",markSection,{passive:true});
markSection();
