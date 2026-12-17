// SVG diagrams use a separate arrangement for narrow screens. Coordinates are
// in drawing units. Node centres and edge endpoints are defined together.
const guideCharts = (() => {
  const charts = new Map();
  const tones = ["flow","control","ref","gray"];
  const color = tone => "var(--"+tone+")";

  function drawing(id, width, height, title, description) {
    const items = [];
    function text(x,y,label,size=16,weight=500,fill="var(--ink)",align="middle"){
      return `<text x="${x}" y="${y}" text-anchor="${align}" font-size="${size}" font-weight="${weight}" fill="${fill}">${esc(label)}</text>`;
    }
    function label(x,y,words,tone="gray",size=14){
      items.push(`<g class="line-label">${text(x,y,words,size,550,color(tone))}</g>`);
    }
    function box(x,y,w,h,r,fill,stroke="none"){
      return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`;
    }
    function glyph(name,x,y,tone){
      return `<g transform="translate(${x} ${y})" fill="none" stroke="${color(tone)}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${paths[name]}</g>`;
    }
    function node(x,y,w,title,sub,{tone="flow",href,symbol,focus=false,h=66}={}){
      const left=x-w/2, top=y-h/2;
      const accent=color(tone);
      const body=box(left,top+3,w,h,11,"var(--shade)")+
        box(left,top,w,h,11,focus?accent:"var(--paper)",focus?accent:"var(--outline)");
      const badge=symbol?box(left+13,y-19,38,38,9,accent).replace("<rect ",'<rect opacity=".10" ')+glyph(symbol,left+20,y-12,tone):"";
      const tx=symbol?left+62:x;
      const align=symbol?"start":"middle";
      const content=body+badge+
        text(tx,sub?y-4:y+6,title,17,650,focus?"var(--on-tone)":"var(--ink)",align)+
        (sub?text(tx,y+18,sub,14.5,480,focus?"var(--on-tone)":"var(--body)",align):"");
      items.push(href?`<a href="#${href}" class="chart-node" aria-label="${title} · ${sub}"><title>查看${title}章节</title>${content}</a>`:content);
    }
    function arrow(path,tone="flow",both=false,style=""){
      const marker=`url(#${id}-${tone})`;
      items.push(`<path d="${path}" class="wire ${style}" stroke="${color(tone)}" marker-end="${marker}" ${both?'marker-start="'+marker+'"':""}/>`);
    }
    function group(on,fn,animate=false){
      items.push(`<g class="${on?animate?'tracing':'':'faint'}">`);
      fn();
      items.push("</g>");
    }
    function svg(){
      const defs=tones.map(t=>`<marker id="${id}-${t}" viewBox="0 0 10 10" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" refX="9" refY="5" orient="auto-start-reverse"><path fill="${color(t)}" d="M0 0 10 5 0 10 2.6 5Z"/></marker>`).join("");
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="${esc(title)}" class="chart-art"><title>${esc(title)}</title><desc>${esc(description)}</desc>
        <defs>${defs}<pattern id="${id}-dot" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="9" cy="9" r=".85" fill="var(--dots)"/></pattern></defs>
        <rect width="100%" height="100%" fill="var(--plot)"/><rect width="100%" height="100%" fill="url(#${id}-dot)" opacity=".7"/>
        ${items.join("")}</svg>`;
    }
    return {text,label,node,box,arrow,group,svg,add:markup=>items.push(markup)};
  }

  function overview(id,small,route){
    const captions={
      all:"工作流组织生成，Runner 驱动调度。参考答案沿绿色虚线直达评估器。",
      flow:"工作流调用任务和模型适配器准备请求，交给运行时生成。取回结果后，工作流解码、解析并合并为预测。",
      control:"Runner 把策略决策提交给运行时。后端每次输出都要通过 Gate 预留和结算，同一份账本记录全部变化。",
      ref:"数据集把标签保存为 Reference。只有评估器会把它与 Prediction 按 SampleKey 配对，模型和策略都拿不到答案。"
    };
    const description="数据集分离题目与参考答案。任务和模型适配器准备输入，工作流调用运行时和调度器，后端通过 Gate 结算。工作流解析结果，评估器再匹配标签。";
    const d=drawing(id,small?332:810,small?626:466,"VBL Runtime 分层架构",description);
    const nodes=[
      ["数据集","Dataset","database","arch-dataset","flow ref"],
      ["任务定义","Task","book","arch-task","flow"],
      ["模型适配","ModelAdapter","chip","arch-model","flow"],
      ["工作流","Workflow","workflow","arch-workflow","flow control"],
      ["解析与合并","combine()","code","arch-data-path","flow ref"],
      ["独立评分","Evaluator","calculator","arch-evaluation","flow ref"],
      ["预算策略","Policy","branch","arch-policy","control"],
      ["调度循环","Runner","pulse","arch-step","control"],
      ["运行时","VBLRuntime","layers","arch-execution","control flow"],
      ["推理后端","Backend","chip","arch-backend","control flow"],
      ["执行许可","Gate","grid","arch-permit","control"],
      ["预算账本","Ledger","database","arch-runtime","control"]
    ];
    const coords=small?
      [[78,49],[254,49],[254,154],[254,259],[78,259],[78,154],[78,364],[254,364],[254,469],[254,574],[78,574],[78,469]]:
      [[118,56],[405,56],[692,56],[692,174],[405,174],[118,174],[118,292],[405,292],[692,292],[692,410],[405,410],[118,410]];
    const w=small?134:196, h=66;
    const active=path=>route==="all"||path.split(" ").includes(route);
    function connect(a,b,words,tone="flow",both=false,paths=tone){
      const [x,y]=coords[a], [u,v]=coords[b];
      const dx=Math.sign(u-x),dy=Math.sign(v-y);
      const left=x+dx*(w/2+2), top=y+dy*(h/2+2);
      const end=u-dx*(w/2+2), bottom=v-dy*(h/2+2);
      const style=tone==="ref"?"reference":tone==="control"?"control":"";
      d.group(active(paths),()=>{
        d.arrow(`M${left} ${top}L${end} ${bottom}`,tone,both,style);
        if(words && (!small||dy))d.label((x+u)/2+(dy?(x>166?-42:42):0),(y+v)/2+(dy?5:-9),words,tone,small?13:14);
      },route!=="all");
    }
    connect(0,1,"TaskInput");
    connect(1,2,"Prompt");
    connect(2,3,small?"请求":"生成请求");
    connect(3,4,"解码文本");
    connect(4,5,small?"预测":"Prediction","flow",false,"flow ref");
    connect(0,5,small?"标签":"Reference","ref");
    connect(6,7,"观察 / 决策","control",true);
    connect(7,8,small?"计划":"计划 / 快照","control",true);
    connect(3,small?7:8,small?"启动":"请求 / 结果",small?"control":"flow",!small,small?"control":"flow control");
    connect(8,9,small?"执行":"执行 / 返回","flow",true,"flow control");
    connect(9,10,"预留 / 结算","control",true);
    connect(10,11,small?"记账":"读写账户","control",true);
    if(small){
      // Request registration is independent of the Runner's control plan.
      d.group(active("flow"),()=>d.arrow("M321 259H322Q329 259 329 266V462Q329 469 322 469H321","flow",true));
      connect(8,11,"","control",true);
    }else{
      d.group(active("control"),()=>{
        d.arrow("M594 187H532Q520 187 520 199V219Q520 233 506 233H419Q405 233 405 247V257","control",false,"control");
        d.label(464,223,"启动","control");
        d.arrow("M601 327V348Q601 357 592 357H127Q118 357 118 366V375","control",true,"control");
        d.label(361,348,"计划写入同一账本","control");
      });
    }
    nodes.forEach(([name,api,symbol,href,paths],i)=>{
      const tone=i===5?"ref":i>=6&&i!==9?"control":"flow";
      d.group(active(paths),()=>d.node(...coords[i],w,name,api,{symbol:small||i===3?null:symbol,href,tone,focus:i===3}));
    });
    return [d.svg(),captions[route]];
  }

  function schema(id,small,key){
    const labeled=key!=="none",gsm=key==="gsm";
    const file=gsm?"GSM8K":"JSONL";
    const adapter=gsm?"GSM8KAdapter":"JsonlAdapter";
    const caption=labeled?"输入和标签共享同一个样本键。工作流只接收 batch.inputs，评分时才按键找到参考值 56。":"这条记录没有标签。工作流照常生成预测，评估器跳过这道题的准确率统计。";
    const d=drawing(id,small?326:770,small?396:274,"样本输入与标签分流",caption);
    const mid=small?163:385, l=small?84:193, r=small?242:577, w=small?146:268;
    const y=small?156:68, end=small?336:213;
    if(small){
      d.node(mid,49,200,file+" · demo-1","原始记录");
      d.arrow("M163 84V121");
    }else{
      d.node(108,y,172,file,"demo-1",{symbol:"database"});
      d.arrow("M196 68H274");
      d.label(235,57,"读取");
    }
    d.node(mid,y,218,"数据适配器",adapter,{focus:true});
    const branch=(x,field,tone)=>{
      const k=Math.sign(x-mid), join=(y+end)/2;
      d.arrow(`M${mid+k*28} ${y+35}V${join-11}q0 11 ${k*11} 11H${x-k*11}q${k*11} 0 ${k*11} 11V${end-35}`,tone,false,tone==="ref"?"reference":"");
      d.label((mid+x)/2+k*14,join-10,field,tone);
    };
    branch(l,gsm?"question":"problem","flow");
    d.node(l,end,w,"进入推理","TaskInput",{symbol:small?null:"workflow"});
    d.group(labeled,()=>{
      branch(r,gsm?"gold_answer":"solution","ref");
      d.node(r,end,w,"只供评分","Reference",{tone:"ref",symbol:small?null:"calculator"});
    });
    if(!labeled)d.label(r,end-51,"无参考值","gray");
    return [d.svg(),caption];
  }

  function model(id,small,{key,counts}){
    const hash=key==="hash";
    const caption="两条路径代表两次独立运行。切换权重时，模型适配器与后端一起切换，数据集和预算策略保持不变。";
    const d=drawing(id,small?326:770,small?391:305,"同一任务的两套模型配置",caption);
    if(small){
      d.node(163,49,196,"同一条提示词",hash?"#### · Prompt":"boxed · Prompt",{focus:true});
      for(const [i,x] of [84,242].entries()){
        d.arrow(`M163 84V101Q163 111 ${163+(i?10:-10)} 111H${x}V145`);
        d.node(x,180,146,i?"DeepSeek":"Qwen","ModelAdapter");
        d.arrow(`M${x} 215V292`);
        d.label(x,258,counts[i]+" tokens","flow");
        d.node(x,327,146,"Transformers","加载对应权重",{tone:"control"});
      }
    }else{
      d.node(108,152,174,"同一条提示词",hash?"#### · Prompt":"boxed · Prompt",{focus:true});
      d.label(367,35,"模型适配","gray",15);
      d.label(655,35,"后端执行","gray",15);
      for(const [i,y] of [94,212].entries()){
        const k=i?1:-1;
        d.arrow(`M197 152H210Q222 152 222 ${152+12*k}V${y-12*k}Q222 ${y} 234 ${y}H263`);
        d.node(367,y,204,i?"DeepSeek":"Qwen","ModelAdapter",{symbol:"code"});
        d.arrow(`M471 ${y}H550`);
        d.label(511,y-10,counts[i]+" tokens","flow");
        d.node(655,y,206,"Transformers",i?"DeepSeek 权重":"Qwen 权重",{tone:"control",symbol:"chip"});
      }
      d.label(367,279,"对话模板 · 分词器","gray",15);
      d.label(655,279,"计算 · 采样 · KV","gray",15);
    }
    return [d.svg(),caption];
  }

  function workflow(id,small,branch){
    const captions={
      both:"示例 11 的总额为 21。推理池预分 16，补答池预留 5。两道题一共用了 14 + 3 个输出 Token。",
      natural:"第一题获配 12，生成 10 个 Token 后得到合法方框答案，归还 2 个额度。它不进入补答池。",
      forced:"第二题用完 4 个推理额度。补答池给新请求分配 4 个，重新 Prefill 后输出 120，实际再消耗 3 个。"
    };
    const d=drawing(id,small?332:808,small?505:416,"两阶段工作流",captions[branch]);
    const m=small?166:404, x1=small?86:208, x2=small?246:600;
    const w=small?146:284, spacing=small?122:100;
    const first=small?52:54, last=first+3*spacing;
    d.node(m,first,small?228:318,"推理池 · 16 Token","判断自然答案是否有效",{focus:true});
    for(const [i,x] of [x1,x2].entries()){
      const k=i?1:-1, top=first+spacing, bottom=top+spacing;
      d.group(branch!==(i?"natural":"forced"),()=>{
        const fork=first+spacing/2;
        d.arrow(`M${m+26*k} ${first+35}V${fork-7}q0 7 ${k*7} 7H${x-8*k}q${8*k} 0 ${8*k} 8V${top-35}`);
        d.node(x,top,w,i?"demo-2 · 无效":"demo-1 · 有效",i?"推理消耗 4":"推理消耗 10",{symbol:small?null:"book"});
        d.arrow(`M${x} ${top+35}V${bottom-35}`,i?"control":"flow");
        d.node(x,bottom,w,i?"补答池 · 5":"直接采用",i?"输出 120 · 用 3":"方框内的 56",{tone:i?"control":"flow",symbol:small?null:i?"chip":"code"});
        const join=bottom+spacing/2;
        d.arrow(`M${x} ${bottom+35}V${join-8}q0 8 ${-8*k} 8H${m+36*k}q${-8*k} 0 ${-8*k} 8V${last-35}`,i?"control":"flow");
        d.label(x+(small?0:k*87),small?join+21:join+22,i?"forced":"natural",i?"control":"flow");
      },branch!=="both");
    }
    d.node(m,last,small?158:300,"合并预测","Prediction",{tone:"ref",symbol:small?null:"layers"});
    return [d.svg(),captions[branch]];
  }

  const calls=[
    [0,2,"snapshot()","读快照","Runner 读取池快照，对齐事件。A、B 刚注册，池里还剩 8 个可分配额度。"],
    [0,1,"decide(ctx)","问策略","首次调度触发策略。Runner 将只读上下文交给 Policy。"],
    [1,0,'Grant("A", 2)',"发 2 给 A","策略返回包含 Grant 的决策。账本还没有变化。"],
    [0,2,"apply_plan()","提交计划","Runner 封装并提交计划。运行时校验成功后，池里剩 6 个，A 有 2 个余额。"],
    [0,2,"snapshot()","复查快照","Runner 再读一次快照，确认池尚未耗尽，仍有请求可以执行。"],
    [0,2,"step()","推进一步","Runner 调用 rt.step()，由运行时推进这个池绑定的后端。"],
    [2,3,"step()","执行","运行时让后端推进一步。后端先检查这次输出能否获得许可。"],
    [3,4,"reserve()","预留","后端为 A 预留 1 个额度。余额降为 1，在途升为 1，消耗仍是 0。"],
    [4,3,"Permit","许可","Gate 返回许可。FakeBackend 在这次许可下生成 Token ID 100。"],
    [3,4,"settle()","结算","后端提交 1 个接受的输出。A 的在途回到 0，累计消耗变为 1。"]
  ];
  function sequence(id,small,step){
    const caption=step<0?"从上到下读。示例从两条请求注册完成开始，展示第一轮调度直到 A 的第一个 Token 结算。":calls[step][4];
    const d=drawing(id,small?334:810,small?560:524,"首次调度与第一个输出",caption);
    const x=small?[36,102,167,232,298]:[89,247,405,563,721];
    const names=small?["调度器","策略","运行时","后端","闸门"]:["Runner","Policy","Runtime","Backend","Gate"];
    x.forEach((cx,i)=>{
      d.add(`<path d="M${cx} 59V${small?542:503}" stroke="var(--gray)" stroke-opacity=".45" stroke-dasharray="4 5" fill="none"/>`);
      const selected=step>=0&&calls[step].slice(0,2).includes(i);
      d.node(cx,39,small?61:132,names[i],"",{h:39,focus:selected,tone:i<3?"control":"flow"});
    });
    calls.forEach(([from,to,method,short],i)=>{
      const k=Math.sign(to-from),y=105+i*(small?47:43);
      const tone=i<5?"control":"flow";
      d.group(step===-1||step===i,()=>{
        if(i===step)d.add(d.box(4,y-25,small?326:802,37,7,"var(--tint)"));
        d.arrow(`M${x[from]} ${y}H${x[to]-k*2}`,tone,false,from>to?"control":"");
        d.label((x[from]+x[to])/2,y-9,small?short:method,tone,small?13.5:15);
      });
    });
    return [d.svg(),caption];
  }

  function ledger(id,small,{values,op}){
    const caption="发放和回收只改变额度所属的账户。结算接受的输出才会增加消耗。";
    const d=drawing(id,small?326:770,small?346:238,"一份预算的四种去向",caption);
    const coords=small?[[75,85],[251,85],[251,287],[75,287]]:[[85,117],[285,117],[485,117],[685,117]];
    const edges=small?[
      ["M86 50V31H234V50",163,21],["M200 120V158H85V120",142,177],
      ["M283 120V252",283,192],["M227 252V120",227,192],["M185 287H141",163,273]
    ]:[
      ["M85 82V44H265V82",175,33],["M265 152V191H85V152",175,212],
      ["M305 82V44H465V82",385,33],["M485 152V191H305V152",395,212],
      ["M505 82V44H685V82",595,33]
    ];
    ["Grant","Reclaim","reserve","refund","settle"].forEach((name,i)=>{
      const [path,tx,ty]=edges[i];
      const tone=name===op?"flow":i%2?"ref":"control";
      d.group(true,()=>{
        d.arrow(path,tone,false,i%2?"reference":"");
        d.label(tx,ty,name,tone,small?14:16);
      },name===op);
    });
    const names=["未分配","请求余额","在途","已消耗"];
    coords.forEach(([x,y],i)=>d.node(x,y,small?128:144,names[i],String(values[i])+" Token",{focus:i===[1,0,2,1,3][["Grant","Reclaim","reserve","refund","settle"].indexOf(op)]}));
    return [d.svg(),caption];
  }

  const renderers={overview,schema,model,workflow,sequence,ledger};
  function update(name,state){
    const chart=charts.get(name);
    chart.state=state;
    chart.draw();
  }

  function setup(){
    const dialog=$("#chart-dialog");
    function enlarge(chart){
      const title=chart.root.getAttribute("aria-label");
      dialog.innerHTML=`<div class="chart-zoom-head"><b>${title}</b>${actionBtn("close","close","关闭架构图")}</div><div class="chart-zoom-canvas"></div><p></p>`;
      const [svg,caption]=renderers[chart.name]("zoom",false,chart.state);
      $(".chart-zoom-canvas",dialog).innerHTML=svg;
      $("p",dialog).textContent=caption;
      dialog.showModal();
      dialog.scrollTop=0;
    }
    dialog.addEventListener("click",e=>{if(e.target.closest("a"))dialog.close()});
    const defaults={overview:"all",workflow:"both",sequence:-1};
    for(const root of $$("figure[data-chart]")){
      const name=root.dataset.chart;
      const title=root.getAttribute("aria-label");
      const filter=$(".chart-filter",root);
      if(!filter){
        root.insertAdjacentHTML("afterbegin",`<div class="chart-filter"><b>${title}</b></div>`);
      }
      const head=$(".chart-filter",root);
      head.insertAdjacentHTML("beforeend",`<span class="chart-tools"><button type="button" class="plain chart-open" aria-label="放大${title}" title="放大架构图">${icon("expand")}</button></span>`);
      root.insertAdjacentHTML("beforeend",'<div class="chart-canvas"></div><figcaption aria-live="polite"></figcaption>');
      const canvas=$(".chart-canvas",root);
      const chart={name,root,state:defaults[name],draw(){
        if(this.state===undefined)return;
        const small=canvas.clientWidth>0&&canvas.clientWidth<600;
        const [svg,caption]=renderers[name](name,small,this.state);
        canvas.innerHTML=svg;
        $("figcaption",root).textContent=caption;
        this.small=small;
      }};
      charts.set(name,chart);
      new ResizeObserver(()=>{
        if(canvas.clientWidth && (!canvas.firstChild||chart.small!==(canvas.clientWidth<600)))chart.draw();
      }).observe(canvas);
      $(".chart-open",head).onclick=()=>enlarge(chart);
      if(filter){
        const attr=name==="overview"?"route":"branch";
        for(const b of $$("button[data-"+attr+"]",filter)){
          b.onclick=()=>{
            select("[data-"+attr+"]",attr,b.dataset[attr]);
            update(name,b.dataset[attr]);
          };
        }
      }
      if(name==="sequence"){
        canvas.insertAdjacentHTML("afterend",'<div class="chart-step"><button>全程</button><button>上一步</button><button>下一步</button><output></output></div>');
        const [all,prev,next]=$$(".chart-step button",root);
        function move(i){
          update(name,i);
          prev.disabled=i<=0;
          next.disabled=i===calls.length-1;
          all.setAttribute("aria-pressed",String(i<0));
          $("output",root).textContent=i<0?calls.length+" 次交互":(i+1)+" / "+calls.length;
        }
        prev.onclick=()=>move(chart.state-1);
        next.onclick=()=>move(chart.state+1);
        all.onclick=()=>move(-1);
        move(-1);
      }
      chart.draw();
    }
  }
  return {setup,update};
})();
