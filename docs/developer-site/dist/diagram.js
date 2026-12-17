// The same isometric projection is used for the trays, circuitry, and token grid.
(() => {
  const cx = 304;
  const gradient = (id, colors, diagonal = false) => `<linearGradient id="${id}" y2="${diagonal ? 1 : 0}" x2="1">${colors.map((color,i)=>`<stop offset="${i/(colors.length-1)}" stop-color="${color}"/>`).join("")}</linearGradient>`;
  const defs = [
    gradient("metal",["#adb4be","#ebeef0","#fff","#bcc2cb","#8e95a0"]),
    gradient("ceramic",["#ebedf0","#fff","#f8fafc","#e9ecf1"],true),
    gradient("base",["#171b21","#494e57","#2a313b","#16191f","#30343a"]),
    gradient("graphite",["#20242b","#484f58","#202329"],true),
    gradient("copper",["#f5560a","#ffa462","#ffce9b","#ff752e","#dc3706"]),
    gradient("frost",["#fff2de","#ffe0c3","#ffb789"],true),
    gradient("top",["#ffb367","#ff7b31","#ff5e12"],true),
    gradient("left",["#ff8133","#ff4c00"],true),
    gradient("right",["#ff5b03","#e43704"],true),
    '<filter id="art-shadow" x="-50%" y="-100%" width="200%" height="300%"><feGaussianBlur stdDeviation="10"/></filter>',
    '<pattern id="mesh" width="6" height="6" patternUnits="userSpaceOnUse"><circle fill="#939ba6" r="1" cx="3" cy="3"/></pattern>'
  ].join("");
  const seq = (n, f) => Array.from({length:n},(_,i)=>f(i)).join("");
  const diamond = (r, y=0) => `M${cx-r} ${y} l${r} ${-r/2} ${r} ${r/2} ${-r} ${r/2}Z`;
  const plate = (y,r,h,edge,top,outline) => `
    <g stroke-linejoin="round">
      <path d="${diamond(r,y+h)}" stroke="${outline}" stroke-width="4" fill="url(#${edge})"/>
      <path d="M${cx-r} ${y}l${r} ${r/2} ${r} ${-r/2}v${h}l${-r} ${r/2} ${-r} ${-r/2}Z" fill="url(#${edge})" stroke="url(#${edge})" stroke-width="3"/>
      <path d="${diamond(r,y)}" stroke="${outline}" stroke-width="4" fill="url(#${top})"/>
      <path d="${diamond(r,y)}" stroke="url(#${top})" stroke-width="2.5" fill="url(#${top})"/>
    </g>`;
  const axes = (y, content) => `<g transform="matrix(1 .5 -1 .5 ${cx} ${y})">${content}</g>`;
  const terminals = (y,r,color,h=7) => [-1,1].map(side=>seq(39,i=>{
    const x=side*(11+i*(r-21)/38);
    return `<path d="M${cx+x} ${y+(r-Math.abs(x))/2}v${h}" stroke="${color}" stroke-width="1.5"/>`
  })).join("");
  const circuit = (y, light) => axes(y, seq(4, side=>`<g transform="rotate(${side*90})" stroke="${light?'#9ba1ab':'#727781'}" stroke-width=".85" fill="none">
    ${seq(14,i=>{
      const x=i*6-39, end=72+((i*7)%16);
      return `<path d="M${x} 34v13l${x*.52} ${Math.abs(x*.52)}V${end}"/><circle cx="${x*1.52}" cy="${end}" r="1.65" fill="${i%5===0?'#ff621e':light?'#fff':'#353a40'}"/>`
    })}
    <path d="M65 87V65H87M70 87V70H87"/><circle cx="80" cy="80" r="3.5"/>
    </g>`));
  const wire = (d, i) => `<path d="${d}" stroke="currentColor" fill="none" stroke-width="1"/>
    <path d="${d}" fill="none" stroke="#ff6319" stroke-width="3.4" stroke-linecap="round" pathLength="100" stroke-dasharray="1 99" class="flow" style="animation-delay:${-i*1.21}s"/>`;
  const bg = `
    <g class="blueprint" fill="none" stroke-width="1">
      ${seq(7,i=>`<path stroke="currentColor" d="M${-80+i*57} 480l700 -350M${-100+i*80} 130l700 350" opacity=".4"/>`)}
      <path stroke="currentColor" stroke-dasharray="4 5" d="M20 219L388 35M20 296L550 31M41 355L561 95M59 57L651 353M8 142L614 445M116 29L606 274M304 7V464"/>
      ${[["M0 154h50l96 48 50 -25"],["M-20 97l84 42h35l66 33 47 -23"],["M-5 339l88 -44v-22l96 -48"],["M20 390l97 -48h45l124 -62"],["M92 455l131 -65v-39"],["M211 466l58 -29v-35"],["M307 416l56 28h68l65 33"],["M366 389l97 49h50l57 29"],["M412 349l88 44h100"],["M349 118l147 -73h66l89 -44"],["M409 150l117 -58h51"],["M443 294l92 -46h130"]].map(([d],i)=>wire(d,i)).join("")}
      ${[[50,154],[117,342],[83,274],[223,390],[500,393],[431,444],[496,45],[535,248],[99,139]].map(([x,y])=>`<circle cx="${x}" cy="${y}" r="3.5" stroke="currentColor" fill="var(--paper)"/>`).join("")}
    </g>
    ${[[78,81],[492,69],[98,403],[527,402],[27,252],[416,33]].map(([x,y])=>`<path d="M${x-5} ${y}h10m-5 -5v10" stroke="var(--muted)" opacity=".55"/>`).join("")}
    <path filter="url(#art-shadow)" fill="#343941" opacity=".25" d="${diamond(182,371)}"/>
    <g stroke="var(--muted)" opacity=".65" stroke-dasharray="4 5" fill="none">
      <path d="M120 131V355M488 131V355M304 39V263M158 149V371M450 149V371"/>
    </g>`;
  const backend = `
    ${plate(353,181,12,'base','graphite','#151920')}
    ${terminals(355,181,'#818790',7)}
    ${plate(345,174,6,'metal','base','#4e555c')}
    ${plate(331,185,13,'base','graphite','#14181d')}
    <path d="${diamond(175,331)}" stroke="#888e99" fill="none"/>
    ${circuit(331,false)}
    ${plate(316,100,11,'base','graphite','#575d62')}
    ${[-1,1].map(s=>seq(5,i=>`<path d="M${cx+s*(20+i*11)} ${420-i*5.5}l${s*6} -3" stroke="${i<3?'#ff6c19':'#9399a2'}" stroke-width="3"/>`)).join('')}
    ${seq(11,i=>`<path d="M${cx-167+i*5} ${346+i*2.5}v6" stroke="#121519" stroke-width="2.5"/>`)}
    <path filter="url(#art-shadow)" fill="#10131c" opacity=".45" d="${diamond(153,309)}"/>`;
  const runtime = `
    ${plate(239,181,12,'metal','ceramic','#888f9a')}
    ${terminals(241,181,'#6d737a',8)}
    ${plate(226,185,11,'metal','ceramic','#9ba1a9')}
    <path d="${diamond(176,226)}" fill="none" stroke="#afb5be"/>
    <path d="${diamond(163,226)}" fill="url(#mesh)" opacity=".35"/>
    ${circuit(226,true)}
    ${plate(218,82,7,'base','graphite','#51555a')}
    ${plate(212,67,6,'copper','top','#ff6521')}
    ${axes(212,'<path d="M-23 -16h12L0 6l11-22h12L0 24Z M-7 -16H7L0 -3Z" fill="white"/>')}
    ${seq(4,i=>`<path d="M${cx+107+i*10} ${271-i*5}l6 -3" stroke="#ff5c10" stroke-width="3"/>`)}
    <path filter="url(#art-shadow)" fill="#8a4d26" opacity=".14" d="${diamond(153,208)}"/>`;
  function cube(x,y,r,h,shade='') {
    const d=r/2;
    return `<g transform="translate(${x},${y})" stroke-linejoin="round" stroke-width="1">
      <path d="M${-r} 0L0 ${-d} ${r} 0 0 ${d}Z" fill="url(#top)" stroke="#ffbe85"/>
      <path d="M${-r} 0L0 ${d}v${h}l${-r} ${-d}Z" fill="url(#left)" stroke="#ff7827"/>
      <path d="M${r} 0L0 ${d}v${h}l${r} ${-d}Z" fill="url(#right)" stroke="#ed5008"/>
      <path d="M${-r} 0L0 ${d}l${r} ${-d}M0 ${d}v${h}" stroke="#ffc68b" opacity=".76" fill="none"/>
      ${shade}
    </g>`;
  }
  const tokens = [];
  for(let a=-2;a<=2;a++) for(let b=-2;b<=2;b++) {
    const x=cx+(a-b)*31,y=126+(a+b)*15.5;
    const floating = a===0&&b===0, empty=(a===-2&&b===1)||(a===1&&b===-2);
    const h = 19;
    tokens.push([y,`<path d="M${x-27} ${y}l27 -13.5 27 13.5 -27 13.5Z" fill="${empty?'none':'#e6500b'}" opacity=".6" stroke="#ef6307" stroke-dasharray="3 2"/>
      ${empty || floating?'':cube(x,y-h,27,h)}`]);
  }
  const policy = `
    ${plate(130,184,9,'copper','frost','#f2884a')}
    <path d="${diamond(174,130)}" stroke="#fe975d" fill="none"/>
    <path d="${diamond(161,130)}" stroke="#fff" fill="none"/>
    ${tokens.sort((a,b)=>a[0]-b[0]).map(item=>item[1]).join('')}
    <path d="M277 46V106M331 46V106M304 59V119" stroke="#bb4400" opacity=".65" stroke-dasharray="3 3"/>
    <g class="lifted">${cube(cx,34,27,21)}</g>
    ${seq(4,i=>`<circle cx="${cx-163+i*9}" cy="${145+i*4.5}" r="1.4" fill="#fff7e9"/>`)}`;
  const layer = (name,index,y,content) => `<a href="#arch-${name.toLowerCase()}" class="assembly" data-layer="${index}" aria-label="了解 ${name} 层">
    <g class="tray">${content}</g>
    <g class="leader">
      <path d="M462 ${y}h42l18 -18h17" fill="none" stroke="currentColor" stroke-width="1.2"/>
      <circle cx="462" cy="${y}" r="4.2" fill="#ff6319" stroke="#fff" stroke-width="1.2"/>
      <text x="548" y="${y-13}">${name}</text>
    </g>
  </a>`;
  document.querySelector("#diagram").innerHTML = `<svg viewBox="0 0 660 480" role="group" aria-label="VBL 三层架构" xmlns="http://www.w3.org/2000/svg">
    <defs>${defs}</defs>${bg}
    ${layer('Backend',2,353,backend)}
    ${layer('Runtime',1,248,runtime)}
    <path d="M304 228v88M158 151v94M450 151v94" fill="none" stroke="#d47c41" stroke-dasharray="4 5" opacity=".8"/>
    ${layer('Policy',0,149,policy)}
    <path d="M304 233v76M304 333v81" fill="none" stroke="var(--muted)" stroke-dasharray="4 5" opacity=".6" pointer-events="none"/>
  </svg>`;
})();
