/* Data Structures & Coding: helpers for algorithm animations (loaded after book.js).
   DSA.player(fig)       -> wires the Back / Play / Step / Reset / Speed controls inside a figure
   player.load(steps, render, traceEl)
                         -> steps: array of objects, each with .line (1-based line of traceEl to highlight, or 0)
                            render(step, i, steps): draws the state for step i
   DSA.cells(values, opts)-> HTML for a row of array cells with indices and pointer labels
   DSA.vars(obj, changed)-> HTML for live variable chips
   DSA.hl(ol)            -> syntax-colors the lines of an <ol class="trace"> (done automatically by load) */
(function(){
"use strict";
const B=window.Book,D=window.DSA=window.DSA||{};
const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
D.esc=esc;
D.hl=ol=>{if(!ol||ol.dataset.hl)return;ol.dataset.hl="1";
  ol.querySelectorAll("li").forEach(li=>{const t=li.textContent;li.innerHTML=B&&B.hlPy?B.hlPy(t):esc(t);});};
D.SPEEDS=[2400,1600,1100,700,420];
D.player=fig=>{
  const q=s=>fig.querySelector(s);
  const prev=q('[data-act="prev"]'),next=q('[data-act="next"]'),play=q('[data-act="play"]'),reset=q('[data-act="reset"]'),spd=q('[data-act="speed"]'),lab=q(".ctl-lab");
  let steps=[],render=()=>{},trace=null,i=0,timer=null;
  const ms=()=>D.SPEEDS[spd?+spd.value:2]||1100;
  const show=k=>{if(!steps.length)return;i=Math.max(0,Math.min(steps.length-1,k));const st=steps[i];
    if(trace){trace.querySelectorAll("li").forEach((li,j)=>li.classList.toggle("on",j===(st.line||0)-1));}
    render(st,i,steps);
    if(prev)prev.disabled=i===0;if(next)next.disabled=i===steps.length-1;
    if(lab)lab.textContent=`Step ${i+1} of ${steps.length}`;};
  const stop=()=>{if(timer){clearTimeout(timer);timer=null;}if(play)play.textContent="Play";};
  const tick=()=>{if(i>=steps.length-1){stop();return;}show(i+1);timer=setTimeout(tick,ms());};
  if(prev)prev.addEventListener("click",()=>{stop();show(i-1);});
  if(next)next.addEventListener("click",()=>{stop();show(i+1);});
  if(reset)reset.addEventListener("click",()=>{stop();show(0);});
  if(play)play.addEventListener("click",()=>{if(timer){stop();return;}if(i>=steps.length-1)show(0);play.textContent="Pause";timer=setTimeout(tick,Math.min(600,ms()));});
  return{load(s,r,t){stop();steps=s;render=r;trace=t||null;if(trace)D.hl(trace);show(0);},go:show,stop,get i(){return i;},get n(){return steps.length;}};
};
/* values: array; opts: {ptr:{name:index}, pc:{name:colorIndex 0..3}, cls:{index:"win|hit|cmp|bad|dim|empty"}, win:[lo,hi] (inclusive), dimOutside:bool, idx:true} */
D.cells=(vals,o)=>{o=o||{};const ptr=o.ptr||{},pc=o.pc||{},cls=o.cls||{};const names=Object.keys(ptr);
  return '<div class="cells-wrap"><div class="cells">'+vals.map((v,k)=>{
    const c=[];if(o.win&&k>=o.win[0]&&k<=o.win[1])c.push("win");else if(o.win&&o.dimOutside)c.push("dim");
    if(cls[k])c.push(cls[k]);if(v===null||v===undefined||v==="")c.push("empty");
    const p=names.filter(n=>ptr[n]===k).map(n=>`<span class="p${pc[n]!=null?pc[n]:names.indexOf(n)%4}">${esc(n)}</span>`).join("");
    return `<div class="cell ${c.join(" ")}"><div class="v">${v===null||v===undefined?"·":esc(v)}</div>${o.idx===false?"":`<div class="ix">${k}</div>`}<div class="pt">${p}</div></div>`;}).join("")+"</div></div>";};
D.vars=(obj,changed)=>{changed=changed||[];return '<div class="vars">'+Object.keys(obj).map(k=>`<span class="${changed.includes(k)?"chg":""}">${esc(k)} = <b>${esc(D.show(obj[k]))}</b></span>`).join("")+"</div>";};
D.show=v=>Array.isArray(v)?"["+v.map(D.show).join(", ")+"]":v===true?"True":v===false?"False":v===null||v===undefined?"None":(v instanceof Set)?(v.size?"{"+[...v].map(D.show).join(", ")+"}":"set()"):(typeof v==="string"&&v.startsWith("'"))?v:String(v);
/* diff helper: which keys changed between two plain objects */
D.changed=(a,b)=>Object.keys(b).filter(k=>JSON.stringify(D.show(a&&a[k]))!==JSON.stringify(D.show(b[k])));
})();
