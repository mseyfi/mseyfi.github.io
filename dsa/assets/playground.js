/* Data Structures & Coding: "Try it yourself" code playgrounds (loaded after book.js and dsa.js).
   Markup in a lesson's content.html:
     <div class="playground" data-pg="two-sum"></div>
     <script type="application/json" class="pg-spec" data-pg="two-sum">{"title": ..., "prompt": "<p>…</p>", "starter": "def …",
       "function": "two_sum", "tests": [{"args": [[2, 7], 9], "expected": [0, 1], "show": true}, …],
       "solution": "def …", "compare": "exact|unordered|unordered_deep|float"}</script>
   Python runs in the browser with Pyodide inside a Web Worker (loaded on the first Run), with a time limit.
   The editor is CodeMirror 5 (from cdnjs); if it cannot load, a plain textarea is used.
   The Python side (running code, tests, comparing results) lives in assets/pg_harness.py, which
   tools/check_code.py also uses to test every reference solution.
   DSA.pg[id] = {spec, getCode(), setCode(s), run(), test()} is exposed for tools/test_playground.py. */
(function(){
"use strict";
const B=window.Book,D=window.DSA=window.DSA||{};
const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const PYODIDE="https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
const CM="https://cdnjs.cloudflare.com/ajax/libs/codemirror/5.65.16/";
const LIMIT=5000;              /* ms per Run / Run tests */
const LOAD_LIMIT=90000;        /* ms to download and start Python */
const me=document.currentScript&&document.currentScript.src||"";
const HARNESS=me?me.replace(/playground\.js(\?.*)?$/,"pg_harness.py$1"):"assets/pg_harness.py";
D.pg={};

/* ---------- the Python engine: one Web Worker shared by every playground on the page ---------- */
const WORKER_SRC=`
let py=null;
self.onmessage=async e=>{const m=e.data;
 if(m.type==="init"){
  try{importScripts(m.base+"pyodide.js");py=await loadPyodide({indexURL:m.base});py.runPython(m.harness);self.postMessage({type:"ready"});}
  catch(err){self.postMessage({type:"fatal",error:String(err&&err.message||err)});}
  return;}
 if(m.type==="job"){
  try{const r=py.globals.get("pg_main")(JSON.stringify(m.job));self.postMessage({type:"result",id:m.id,result:JSON.parse(r)});}
  catch(err){self.postMessage({type:"result",id:m.id,result:{ok:false,out:"",error:String(err&&err.message||err)}});}}
};`;
const E={worker:null,ready:null,ok:false,queue:Promise.resolve(),seq:0,waiting:{}};
E.start=function(){
 if(E.ready)return E.ready;
 E.ready=new Promise((resolve,reject)=>{
  const fail=msg=>{try{if(E.worker)E.worker.terminate();}catch(e){}E.worker=null;E.ready=null;E.ok=false;reject(new Error(msg));};
  const t=setTimeout(()=>fail("Python did not load in time. Check your internet connection and try again."),LOAD_LIMIT);
  fetch(HARNESS).then(r=>{if(!r.ok)throw new Error("harness "+r.status);return r.text();}).then(harness=>{
   let w;try{w=new Worker(URL.createObjectURL(new Blob([WORKER_SRC],{type:"text/javascript"})));}
   catch(e){clearTimeout(t);fail("This browser cannot run Python here (no Web Workers).");return;}
   E.worker=w;
   w.onmessage=e=>{const m=e.data;
    if(m.type==="ready"){clearTimeout(t);E.ok=true;resolve();}
    else if(m.type==="fatal"){clearTimeout(t);fail("Python could not start: "+m.error);}
    else if(m.type==="result"&&E.waiting[m.id]){E.waiting[m.id](m.result);delete E.waiting[m.id];}};
   w.onerror=e=>{clearTimeout(t);fail("Python could not start"+(e&&e.message?": "+e.message:"."));};
   w.postMessage({type:"init",base:PYODIDE,harness});
  }).catch(()=>{clearTimeout(t);fail("Could not download Python. Check your internet connection and try again.");});
 });
 return E.ready;};
/* run one job; onState("loading"|"running") updates the UI; resolves to the harness result,
   or {timeout:true} / {fatal:"…"} */
E.run=function(job,onState){
 const go=()=>{
  if(!E.ok)onState("loading");
  return E.start().then(()=>new Promise(resolve=>{
   onState("running");
   const id=++E.seq;
   const timer=setTimeout(()=>{delete E.waiting[id];try{E.worker.terminate();}catch(e){}E.worker=null;E.ready=null;E.ok=false;resolve({timeout:true});},LIMIT);
   E.waiting[id]=r=>{clearTimeout(timer);resolve(r);};
   E.worker.postMessage({type:"job",id,job});
  }),err=>({fatal:err.message}));};
 const p=E.queue.then(go,go);E.queue=p.catch(()=>{});return p;};
D.pgEngine=E;

/* ---------- CodeMirror 5, loaded once; textarea until (and unless) it arrives ---------- */
let cmP=null;
const addScript=src=>new Promise((res,rej)=>{const s=document.createElement("script");s.src=src;s.onload=res;s.onerror=rej;document.head.appendChild(s);});
function loadCM(){
 if(cmP)return cmP;
 const l=document.createElement("link");l.rel="stylesheet";l.href=CM+"codemirror.min.css";document.head.appendChild(l);
 cmP=addScript(CM+"codemirror.min.js").then(()=>addScript(CM+"mode/python/python.min.js")).then(()=>window.CodeMirror);
 return cmP;}

/* ---------- one playground ---------- */
function build(host,spec,slug){
 const id=host.dataset.pg,key=`dsa.pg.${slug}.${id}`,uid="pg-"+id;
 const shown=spec.tests.filter(t=>t.show!==false).length,hidden=spec.tests.length-shown;
 host.classList.add("pg");host.setAttribute("role","region");host.setAttribute("aria-labelledby",uid+"-t");
 host.innerHTML=`<div class="pg-head"><span class="pg-kick">Try it yourself</span><h3 class="plain pg-title" id="${uid}-t">${esc(spec.title)}</h3></div>
<div class="pg-task">${spec.prompt}</div>
<div class="pg-tests-info">${spec.tests.length} tests: ${shown} you can see${hidden?`, ${hidden} hidden`:""}. Your function is <code>${esc(spec.function)}</code>.</div>
<label class="pg-lab" for="${uid}-code">Your code <span>(Python 3)</span></label>
<div class="pg-ed"><textarea id="${uid}-code" class="pg-ta" spellcheck="false" autocapitalize="off" autocomplete="off" autocorrect="off" rows="10"></textarea></div>
<p class="pg-keys">Tab adds 4 spaces. Press Esc, then Tab, to leave the editor. Ctrl+Enter (⌘+Enter on a Mac) runs the tests.</p>
<div class="pg-btns">
<button type="button" class="btn" data-pga="run" title="Run your code and show what it prints">Run</button>
<button type="button" class="btn primary" data-pga="test" title="Check your function on every test">Run tests</button>
<button type="button" class="btn" data-pga="reset">Reset code</button>
${spec.solution?'<button type="button" class="btn" data-pga="sol">Show a solution</button>':""}
<span class="pg-status" role="status" aria-live="polite"></span></div>
<div class="pg-confirm" hidden><span>Try a little longer first? The solution opens below your code. Your code stays.</span>
<button type="button" class="btn" data-pga="sol-yes">Yes, show it</button><button type="button" class="btn" data-pga="sol-no">Not yet</button></div>
<div class="pg-out" aria-live="polite"><div class="pg-empty">Output will appear here. Press <b>Run</b> to run your code, or <b>Run tests</b> to check your function.</div></div>
<div class="pg-sol" hidden><div class="pg-sol-h">One solution</div><pre class="pg-solcode"></pre>
<button type="button" class="btn" data-pga="sol-copy">Put it in the editor</button></div>`;
 const q=s=>host.querySelector(s);
 const ta=q(".pg-ta"),out=q(".pg-out"),status=q(".pg-status"),btns=[...host.querySelectorAll(".pg-btns .btn")];
 let saved=null;try{saved=B.store.get(key,null);}catch(e){}
 ta.value=typeof saved==="string"?saved:spec.starter;
 let cm=null,saveT=null;
 const getCode=()=>cm?cm.getValue():ta.value;
 const save=()=>{clearTimeout(saveT);saveT=setTimeout(()=>{const c=getCode();if(c===spec.starter){try{localStorage.removeItem(key);}catch(e){}}else B.store.set(key,c);},300);};
 const setCode=s=>{if(cm)cm.setValue(s);else ta.value=s;save();};
 ta.addEventListener("input",save);
 /* textarea fallback keys: Tab = 4 spaces, Esc releases Tab */
 let escaped=false;
 ta.addEventListener("keydown",e=>{
  if(e.key==="Escape"){escaped=true;return;}
  if(e.key==="Tab"&&!escaped&&!e.shiftKey){e.preventDefault();const s=ta.selectionStart,en=ta.selectionEnd;ta.value=ta.value.slice(0,s)+"    "+ta.value.slice(en);ta.selectionStart=ta.selectionEnd=s+4;save();return;}
  if(e.key==="Enter"&&(e.ctrlKey||e.metaKey)){e.preventDefault();doTest();return;}
  escaped=false;});
 loadCM().then(CodeMirror=>{
  if(!CodeMirror)return;
  cm=CodeMirror.fromTextArea(ta,{mode:"python",lineNumbers:true,indentUnit:4,tabSize:4,indentWithTabs:false,
   viewportMargin:Infinity,lineWrapping:false,
   extraKeys:{Tab:c=>{if(c.somethingSelected())c.indentSelection("add");else c.replaceSelection("    ","end");},
    "Shift-Tab":c=>c.indentSelection("subtract"),
    Esc:c=>{c.getInputField().blur();const b=q('[data-pga="run"]');if(b)b.focus();},
    "Ctrl-Enter":()=>doTest(),"Cmd-Enter":()=>doTest()}});
  const inp=cm.getInputField();inp.setAttribute("aria-label","Your code (Python 3)");inp.id=uid+"-code";
  cm.on("change",save);host.classList.add("pg-cm");
 }).catch(()=>{host.classList.add("pg-nocm");});

 const busy=on=>{btns.forEach(b=>{if(b.dataset.pga!=="sol")b.disabled=on;});host.classList.toggle("pg-busy",on);};
 const onState=s=>{status.innerHTML=s==="loading"?'<span class="pg-spin" aria-hidden="true"></span>Loading Python… (first time takes a few seconds)':'<span class="pg-spin" aria-hidden="true"></span>Running…';};
 const pre=(cls,txt)=>`<pre class="${cls}">${esc(txt)}</pre>`;
 const outBlock=t=>t?`<div class="pg-sub">Printed output</div>${pre("pg-stdout",t)}`:"";
 function special(r){
  if(r.timeout)return `<div class="pg-sum bad">Time limit exceeded</div><p class="pg-note">Your code ran for more than ${LIMIT/1000} seconds, so it was stopped. Look for a loop that never ends, for example a <code>while</code> loop whose pointers never move.</p>`;
  if(r.fatal)return `<div class="pg-sum bad">Python is not available</div><p class="pg-note">${esc(r.fatal)}</p>`;
  return null;}
 function showRun(r){
  out.innerHTML=special(r)||(r.error?`<div class="pg-sum bad">Error</div>${outBlock(r.out)}<div class="pg-sub">What went wrong</div>${pre("pg-err",r.error)}`
   :`<div class="pg-sum ok">Ran without errors</div>${r.out?outBlock(r.out):'<p class="pg-note">Nothing was printed. Add a <code>print(...)</code> line to see a result.</p>'}`);}
 function showTests(r){
  const sp=special(r);if(sp){out.innerHTML=sp;return;}
  if(r.error&&!r.results.length){out.innerHTML=`<div class="pg-sum bad">Your code did not run</div>${outBlock(r.out)}<div class="pg-sub">What went wrong</div>${pre("pg-err",r.error)}`;return;}
  const all=r.passed===r.total;
  const rows=r.results.map(t=>{const hid=!t.show,res=t.pass?'<span class="pg-pass">Pass</span>':'<span class="pg-fail">Fail</span>';
   return `<tr class="${t.pass?"ok":"bad"}"><td data-label="Test">${t.i}</td><td data-label="Input"><code>${hid?"hidden test":esc(t.input)}</code></td><td data-label="Expected"><code>${hid?"hidden":esc(t.expected)}</code></td><td data-label="Got"><code>${hid&&!t.error?"hidden":esc(t.got)}</code></td><td data-label="Result">${res}</td></tr>`;}).join("");
  const firstErr=r.results.find(t=>t.error);
  const firstFail=r.results.find(t=>!t.pass&&!t.error);
  let help="";
  if(firstErr)help+=`<div class="pg-sub">Error in test ${firstErr.i}</div>${pre("pg-err",firstErr.error)}`;
  else if(firstFail&&!firstFail.show)help+=`<p class="pg-note">A hidden test failed. Think about edge cases: an empty input, one element, repeated values, negative numbers.</p>`;
  const printed=r.results.filter(t=>t.out).slice(0,1).map(t=>`<div class="pg-sub">Printed during test ${t.i}</div>${pre("pg-stdout",t.out)}`).join("");
  out.innerHTML=`<div class="pg-sum ${all?"ok":"bad"}">${r.passed} / ${r.total} tests passed${all?" — well done!":""}</div>
<div class="tblw pg-tw"><table class="tb pg-table"><thead><tr><th scope="col">#</th><th scope="col">Input</th><th scope="col">Expected</th><th scope="col">Got</th><th scope="col">Result</th></tr></thead><tbody>${rows}</tbody></table></div>${help}${printed}`;
  if(all){try{const k="dsa.pg.solved",s=new Set(B.store.get(k,[]));s.add(slug+"/"+id);B.store.set(k,[...s]);}catch(e){}}}
 const job=mode=>({mode,code:getCode(),function:spec.function,tests:spec.tests,compare:spec.compare||"exact"});
 function go(mode){busy(true);out.classList.add("pg-wait");
  return E.run(job(mode),onState).then(r=>{status.textContent="";out.classList.remove("pg-wait");busy(false);(mode==="run"?showRun:showTests)(r);return r;});}
 const doRun=()=>go("run"),doTest=()=>go("tests");
 const confirmBox=q(".pg-confirm"),solBox=q(".pg-sol");
 host.addEventListener("click",e=>{const b=e.target.closest("[data-pga]");if(!b)return;const a=b.dataset.pga;
  if(a==="run")doRun();else if(a==="test")doTest();
  else if(a==="reset"){setCode(spec.starter);out.innerHTML='<div class="pg-empty">The code is back to the start. Press <b>Run tests</b> when you are ready.</div>';}
  else if(a==="sol"){if(!solBox.hidden){solBox.hidden=true;b.textContent="Show a solution";return;}confirmBox.hidden=false;q('[data-pga="sol-yes"]').focus();}
  else if(a==="sol-no"){confirmBox.hidden=true;q('[data-pga="sol"]').focus();}
  else if(a==="sol-yes"){confirmBox.hidden=true;const sc=q(".pg-solcode");sc.innerHTML=B.hlPy?B.hlPy(spec.solution):esc(spec.solution);solBox.hidden=false;q('[data-pga="sol"]').textContent="Hide the solution";}
  else if(a==="sol-copy"){setCode(spec.solution);(cm||ta).focus();}});
 D.pg[id]={spec,getCode,setCode,run:doRun,test:doTest,host};}

/* "Example" boxes: color the >>> lines as Python and the result lines as output */
function examples(){
 document.querySelectorAll("pre.ex-io").forEach(p=>{if(p.dataset.hl)return;p.dataset.hl="1";
  p.innerHTML=p.textContent.split("\n").map(l=>{const m=/^(>>> |\.\.\. )(.*)$/.exec(l);
   return m?`<span class="ex-p">${esc(m[1])}</span>${B.hlPy?B.hlPy(m[2]):esc(m[2])}`:`<span class="ex-o">${esc(l)}</span>`;}).join("\n");});}
function init(){
 examples();
 const art=document.querySelector("[data-lesson]");const slug=art?art.dataset.lesson:location.pathname;
 document.querySelectorAll(".playground[data-pg]").forEach(host=>{
  const sEl=document.querySelector(`script.pg-spec[data-pg="${host.dataset.pg}"]`);
  let spec=null;try{spec=JSON.parse(sEl.textContent);}catch(e){host.innerHTML='<p class="pg-note">This exercise could not be loaded.</p>';return;}
  build(host,spec,slug);});}
if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",init);else init();
})();
