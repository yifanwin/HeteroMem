"""Build a standalone viewer with selected comparison traces embedded."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--v3", action="store_true", help="Embed V3 development runs and show every decision")
parser.add_argument("--v31", action="store_true", help="Embed paired V3 and V3.1 pilot decisions")
parser.add_argument("--v32", action="store_true", help="Embed V3.1-C and V3.2 paired decisions")
parser.add_argument("--v33", action="store_true", help="Embed V3.2 and V3.3 paired decisions")
parser.add_argument("--v4", type=Path, help="V4 batch directory")
args = parser.parse_args()
destination = ROOT / "reports/delivery/v2/Replay.html"
samples = [
    ("开发演示 · 两次正确交接", "demo/mixed/091c541b/0", 6),
    ("失败一 · 专家改错", "main/mixed/229db497/1", 14),
    ("第二版 · 只保留扫描仪输入", "v2/mixed/229db497/1", 16),
    ("失败二 · 回查了别处", "main/mixed/041d7853/1", 34),
    ("第二版 · 迟到证据触发重算", "v2/mixed/041d7853/1", 27),
    ("第二版 · 预算耗尽", "v2/mixed/2d1d9ac8/0", 27),
    ("不预留 · 同关通关", "grounded/mixed/2d1d9ac8/0", 27),
    ("追加关 · 第二版通关", "transfer/v2/mixed/9da0c9f5/2", 59),
]
if args.v3:
    destination = ROOT / "outputs/qwen4-deepseek/v3-dev/Replay.html"
    samples = [(f"V3 开发关 · {group}", f"qwen4-deepseek/v3-dev/{group}/091c541b/0", 1)
               for group in ("mixed", "large")]
if args.v31 or args.v32 or args.v33:
    version = "v3.3" if args.v33 else "v3.2" if args.v32 else "v3.1"
    destination = ROOT / f"outputs/qwen4-deepseek/{version}/Replay.html"
    table = destination.with_name("paired_episodes.csv")
    if args.v31 or not table.exists():
        table = destination.with_name("pilot_episodes.csv")
    with table.open() as file:
        rows = list(csv.DictReader(file))
    samples = []
    for row in sorted(rows, key=lambda r: (r["case"], r["seed"])):
        case, seed, v = row["case"], row["seed"], row["variant"]
        label = "V3" if v == "v3" else "V3.1-" + v.upper()
        folder = "v3" if v == "v3" else "v3.1/" + v
        if v in ("v32", "v33"):
            label, folder = "V3." + v[-1], "v3." + v[-1]
        samples.append((f"{case} · 排列 {seed} · {label}", f"qwen4-deepseek/{folder}/mixed/{case}/{seed}", 1))
if args.v4:
    destination = args.v4 / "Replay.html"
    records = [dict(name=" · ".join(path.relative_to(args.v4).parts[:3]), start=1,
                    row=json.loads(path.read_text())) for path in sorted(args.v4.glob("*/*/*/trace.json"))]
    if not records:
        parser.error("No V4 traces in that directory")
else:
    records = [dict(name=name, start=start, row=json.loads((ROOT / "outputs" / p / "trace.json").read_text()))
               for name, p, start in samples]
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HeteroMem · 协作回放</title><style>
*{box-sizing:border-box}body{background:#f0f5f5;color:#142f40;font:16px/1.55 system-ui,"Microsoft YaHei",sans-serif;margin:0}
header{background:#102d3d;color:white;padding:20px 5%}main{max-width:1260px;margin:auto;padding:22px}
strong{color:#71e4c4;font-size:23px;margin-right:22px}button,select,label{cursor:pointer;border:1px solid #bdcfce;border-radius:7px;padding:8px 13px;background:white;color:#153441;font:inherit}
button:hover,label:hover{border-color:#008577}button:disabled{opacity:.4}select{max-width:100%}
.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.grow{flex:1}h1{font-size:26px;margin:0 0 8px;overflow-wrap:anywhere}h2{font-size:17px;margin:10px 0;color:#00796f}
.grid{display:grid;grid-template-columns:28% 1fr;gap:18px;margin:17px 0}
article,nav,.bar{background:white;border-radius:12px;padding:18px}
nav{max-height:73vh;overflow:auto;padding:10px}
nav button{display:block;text-align:left;font-size:14px;border:0;width:100%;margin-bottom:4px;overflow-wrap:anywhere}
.on{background:#00796f;color:white}.bad{color:#ad411c}.bad.on{color:#ffe1c0}
pre{font:14px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f7f8;padding:13px;border-radius:8px}
#legend,small{color:#536e7c}summary{cursor:pointer;font-weight:600;margin:13px 0}code{font-weight:bold}
#votes{white-space:pre-wrap;overflow-wrap:anywhere;color:#00685f;background:#e6f6f2;padding:12px;margin:12px 0}
@media(max-width:780px){.grid{display:flex;flex-direction:column}nav{max-height:180px}main{padding:10px}}
</style><header><strong>HeteroMem</strong> 协作密室 · 离线轨迹回放</header>
<main><div class="row"><select id="list"></select><label>打开本地 trace.json<input hidden type="file" id="file" accept=".json"></label><span class="grow" id="meta"></span></div>
<div class="bar row" style="margin-top:15px"><button id="prev">上一步</button><input class="grow" type="range" id="range" min="1"><button id="next">下一步</button><span id="count"></span></div>
<div class="grid"><nav id="events"></nav><article>
<h1 id="title"></h1><div id="legend"></div><div id="votes"></div>
<details hidden open id="leader"><summary id="phase"></summary><pre id="plan"></pre></details>
<details hidden open id="planner"><summary>任务状态与提交依据</summary><pre id="guidance"></pre></details>
<details hidden id="hints"><summary id="hintTitle"></summary><pre id="combos"></pre></details>
<h2>输入引用 · 点击追溯来源</h2><div class="row" id="refs"></div><pre id="args"></pre>
<h2>原生返回与线索</h2><pre id="output"></pre>
<details open><summary>用途状态变化</summary><pre id="changes"></pre></details>
<details id="review"><summary>决策、模型输入与输出</summary><pre id="raw"></pre></details>
</article></div><small>红字表示显式错误。✓ 只在原生提交成功后出现。★ 表示经过复核。V3 逐轮显示通信与无效动作，E 编号对应实际环境操作。键盘左右键可切换。</small></main>
<script>
const cases=DATA_HERE;
const el=id=>document.getElementById(id), put=(id,v)=>el(id).textContent=typeof v==='string'?v:JSON.stringify(v,null,2);
let t,i;
const action={investigate:'调查',tool_call:'操作工具',use_item:'使用物品',submit_answer:'提交',request_evidence:'请求取证',request_expert:'请求复核',wait:'等待',invalid:'无效动作'};
const stop={win:'已通关',blocked:'停滞',step_limit:'达到步数上限',call_limit:'达到调用上限'};
function timeline(row){
 if(!['v3','v4'].includes(row.config.profile))return row;
 const events=row.decisions.map((d,j)=>d.event?row.events[d.after]:{
   id:'D'+(j+1),role:d.role,node:(d.chosen||{}).node_id||'',op:(d.chosen||{}).action||'invalid',
   refs:{},args:d.chosen||{},error:d.invalid,result:d.invalid||d.reply||d.suppressed||'无环境操作',changes:{}});
 return {...row,events,decisions:row.decisions.map((d,j)=>({...d,turn:j}))};
}
function add(c){el('list').add(new Option(c.name,cases.indexOf(c)))}
function load(k){
 const c=cases[k];t=timeline(c.row);el('list').value=k;el('range').max=t.events.length;
 put('meta',[t.case,['v5','v6','v7'].includes(t.config.variant)?(t.config.leader_version||t.config.variant)+' · '+t.group:t.config.variant||t.group,'排列 '+t.seed,stop[t.stop],t.calls.length+' 次调用'].join('  /  '));
 el('events').replaceChildren();
 t.events.forEach((e,j)=>{
 const b=document.createElement('button'); b.onclick=()=>draw(j);
 const m=(t.messages||[]).filter(x=>x.turn===j+1).map(x=>x.id);
 if((t.plans||[]).some(p=>p.call+1===t.decisions[j].actor_call))m.push('队长');
 b.textContent=e.id+(m.length?' · '+m.join(','):'')+'   '+e.role+'  '+(e.node||action[e.op])+(e.result.is_win?' ✓':t.decisions.some(d=>d.review&&(d.turn===j||(d.after===j&&d.choice<(d.options||[]).length)))?' ★':'');
 el('events').append(b)});
 draw(c.start-1)
}
function draw(j){
 i=Math.min(t.events.length-1,Math.max(0,j)); const e=t.events[i],ds=t.decisions.filter(d=>(d.turn===undefined?d.after:d.turn)===i),d=ds[ds.length-1];
 el('range').value=i+1;el('prev').disabled=!i;el('next').disabled=i+1===t.events.length;
 put('count',e.id+' / '+t.events.length);
 Array.from(el('events').children).forEach((b,k)=>b.className=(t.events[k].error?'bad ':'')+(k===i?'on':''));
 const b=el('events').children[i],nav=el('events'); nav.scrollTop+=b.getBoundingClientRect().top-nav.getBoundingClientRect().top-nav.clientHeight/3;
 put('title',e.role+' 区  /  '+action[e.op]+'  ·  '+e.node);
 put('legend','目标 '+t.goal+'   ·   '+(e.result.is_win?'原生提交成功':e.error?'显式错误':'本步无显式错误'));
 const c=d&&t.calls[d.actor_call-1],r=d&&d.review&&t.calls[d.expert_call-1];
 const p=(t.plans||[]).filter(x=>x.call<d.actor_call).pop(),leader=p&&t.calls[p.call-1];
 el('leader').hidden=!p;
 if(p){
   put('phase','团队调用 #'+p.call+' · 队长规划 · '+p.trigger+(leader.error?' · 计划被拒':''));
   const lines=c.prompt[1].content.split('\\n').filter(s=>/^(Team plan|[ABC] (pending|verified|delivered|accepted|test|failed|mismatch|withdrawn) )/.test(s));
   put('plan',lines.join('\\n')||leader.error);
 }
 const final=d&&t.calls[(d.final_call||d.actor_call)-1], hints=final&&final.candidates;
 el('planner').hidden=!(final&&(final.guidance||final.tasks));
 if(final&&final.tasks)put('guidance',final.tasks);
 if(final&&final.guidance)put('guidance',final.guidance.join('\\n'));
 el('hints').hidden=!hints;
 if(hints){
   const choices=hints[e.node]||[];
   const match=choices.findIndex(o=>Object.keys(o).length===Object.keys(e.refs).length&&Object.keys(o).every(k=>o[k]===e.refs[k]));
   put('hintTitle','最终决策时的参数候选'+(match<0?'':' · 引用与本设备第 '+(match+1)+' 组相同'));
   put('combos',hints);
 }
 if(d&&d.turn!==undefined){
   const tag=d.captain_direct?'队长直接执行 '+d.trigger:d.team_review?'团队重规划 '+d.trigger:d.restart?'停滞恢复':d.recovery?'重新选择任务':d.cycle?'循环请求':'';
   put('votes',(tag?tag+' · ':'')+c.role+' 区 '+c.model+' 初选 '+c.raw+(r?' → '+r.model+(d.captain_direct?' 直接执行 ':' 复核 ')+r.raw+' → '+d.role+(d.captain_direct?' 区执行':' 区决定 '+(t.calls[(d.final_call||d.actor_call)-1].raw)):''));
 }else put('votes',!d?'按公开协议执行，无额外模型调用':('初选 '+c.token+'  ·  '+c.model+(r?'   →   复核 '+r.token+'  ·  '+r.model+'   /   '+d.trigger:'   ·   未复核')+(d&&d.suppressed?'   /   '+d.suppressed:'')));
 if(d&&t.messages){
   const comm=t.messages.filter(m=>m.turn===i+1||(d.inbox||[]).includes(m.id));
   for(const m of comm)el('votes').textContent+='\\n'+(m.turn===i+1?'发送 ':'收到 · 未验证 ')+m.id+' '+m.sender+' → '+m.to+' '+m.kind+' '+m.node+(m.port?'.'+m.port:'')+' '+m.ref+' '+m.reason;
   if(d.retracted)el('votes').textContent+='\\n已撤回 '+d.retracted;
   if(d.message_error)el('votes').textContent+='\\n附言未送达 '+d.message_error;
   for(const x of t.feedback.filter(x=>x.event===e.id))el('votes').textContent+='\\n'+x.id+' '+x.status;
 }
 const reopened=(t.reopened||[]).filter(x=>x.event===e.id);
 if(reopened.length)el('votes').textContent+='  ·  重新排入议程 '+reopened.map(x=>x.target).join(', ');
 if(d&&d.options)el('votes').textContent+='  ·  '+d.options.length+' 组输入可选';
 el('refs').replaceChildren();
 for(const [p,v] of Object.entries(e.refs)){
 let b=document.createElement('button');b.textContent=p+' ← '+v;b.disabled=v[0]!=='E';b.onclick=()=>draw(t.events.findIndex(x=>x.id===v.split('.')[0]));el('refs').append(b)}
 put('args',Object.keys(e.args).length?e.args:'无输入参数');put('output',e.result);put('changes',Object.keys(e.changes).length?e.changes:'无变化');
 el('review').hidden=!ds.length;put('raw',ds.map(v=>({decision:v,leader,actor:t.calls[v.actor_call-1],expert:t.calls[v.expert_call-1],final:t.calls[v.final_call-1]})))
}
cases.forEach(add);el('list').onchange=e=>load(+e.target.value);el('range').oninput=e=>draw(+e.target.value-1);
el('prev').onclick=()=>draw(i-1);el('next').onclick=()=>draw(i+1);document.onkeydown=e=>{if(['INPUT','SELECT'].includes(e.target.tagName))return;if(e.key==='ArrowLeft')draw(i-1);if(e.key==='ArrowRight')draw(i+1)};
el('file').onchange=async e=>{const f=e.target.files[0];if(!f)return;const row=JSON.parse(await f.text());cases.push({name:row.group+' '+row.case+' / '+row.seed,row,start:1});add(cases[cases.length-1]);load(cases.length-1)};
const query=new URLSearchParams(location.search);
const pos=cases.findIndex(c=>c.row.case===query.get('case')&&String(c.row.seed)===query.get('seed')&&(!query.has('group')||query.get('group')===c.row.group));
load(Math.max(0,pos));
if(pos>=0&&query.has('turn'))draw(Number(query.get('turn'))-1);
</script></html>"""
destination.write_text(
    page.replace("DATA_HERE", json.dumps(records, ensure_ascii=False).replace("<", r"\u003c")))

