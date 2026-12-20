"""Offline browse-by-chart UI. Only the SFT training records are embedded."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from .mix_index import ROOT,read
from .mix_check import locked
from .rl_metrics import csvout
from . import real

DEST=Path("reports/chart_mix_v2")
OPS={"rank_label":"排名找名称或年份","rank_value":"排名读数","lookup":"由数值找名称","compare":"直接比较",
     "native_label":"原题找名称","native_read":"原题读数","series":"跨系列比较","color":"看图例找颜色",
     "legend":"看颜色找图例","series_count":"数系列","count":"数柱子","read":"读取单值","sum":"求和","difference":"求差"}

PAGE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一张图，两种问题 · 训练示范</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f1;color:#163935;font:16px/1.5 system-ui,sans-serif;margin:0}
main{max-width:1260px;margin:auto;padding:30px 22px 60px}header,.row,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.between{justify-content:space-between}h1{font-size:clamp(24px,3vw,38px);margin:4px 0;letter-spacing:-.025em}
small,.muted{color:#526b65;font-size:14px}p{margin:8px 0}header{border-bottom:2px solid #163935;padding-bottom:14px}
nav{margin:20px 0 10px}input,button,select{border:1px solid #c4cfca;border-radius:8px;background:white;padding:8px 12px;font:inherit;color:inherit}
button,summary,select{cursor:pointer}button:hover{border-color:#126656}button:disabled{opacity:.5;cursor:default}
input{min-width:200px;flex:1}#stat{font-weight:600;color:#116456}button.active,button.primary{background:#135d50;color:white}
#grid{display:grid;grid-template-columns:1fr 1fr;align-items:start;gap:16px;margin-top:16px}
section,details{padding:17px;background:white;border:1px solid #d4dfda;min-width:0;border-radius:13px}
h2{font:600 20px/1.4 system-ui;margin:9px 0 14px;overflow-wrap:anywhere}
#chart{position:relative;margin:10px auto;width:fit-content;max-width:100%}#chart img{display:block;max-width:100%;height:auto;max-height:620px}
#chart span{position:absolute;border:3px solid #da581c;background:#ed69150a;pointer-events:none}
#chart span+span{border-color:#1977bb}figure{margin:8px 0;padding:10px;background:#f5f7f4;border-radius:9px;min-width:0}
figure img{max-width:100%;height:165px;object-fit:contain;display:block;margin:0 auto}
#views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:9px}
figcaption{margin-bottom:6px;font-size:14px}#answer{font-size:21px;color:#105a48;margin-top:10px}
details{margin:14px 0}summary{font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#163935;color:white;padding:14px;border-radius:8px}
#siblings{margin:9px 0}#siblings button{font-size:14px;padding:6px 10px}
@media(max-width:800px){#grid{grid-template-columns:1fr}main{padding:18px 12px}#chart img{max-height:420px}}
</style></head><body><main>
<header><div><small>QWEN3-VL-4B　/　CHARTQA　/　混合训练集 V2</small><h1>同一张图，问题变了该看哪里？</h1></div><div id="stat"></div></header>
<p>点击同图的另一道题，观察框的位置和答案类型。下方是监督微调示范。模型先收到预览图和问题，只有发出放大请求后才会得到局部图。</p>
<nav><select id="op" aria-label="题型"><option value="">全部题型</option></select>
<select id="calls" aria-label="调用次数"><option value="">全部调用次数</option><option value="0">直接回答</option><option value="1">放大一次</option><option value="2">放大两次</option></select>
<select id="type" aria-label="答案类型"><option value="">全部答案</option><option value="word">单词</option><option value="color">颜色</option><option value="digits">数字</option><option value="count">计数类</option></select>
<input id="find" type="search" placeholder="搜索题目、答案或图片编号" aria-label="搜索"></nav>
<div class="row between"><div class="row"><button id="prev">上一题</button><button id="next">下一题</button>
<button id="random">随机一题</button><button id="first">回到首例</button></div><small id="where"></small></div>
<div id="holder"><div id="grid">
<section><small id="key"></small><h2>原图与示范选框</h2><div id="chart"></div>
<div class="muted">橙色对应第一次放大，蓝色对应第二次。框只供核对，原始图片没有叠加标记。</div></section>
<section><small>这张图还可以怎么问？</small><div id="siblings" class="row"></div>
<div class="row"><small id="tag"></small><button id="partner">切换成对问题</button></div>
<h2 id="question"></h2><div id="views"></div>
<div class="row"><button class="primary" id="step">下一步</button><button id="all">全部展开</button><button id="reset">只看预览</button></div>
<div id="answer"></div><div class="muted" id="explain"></div></section></div>
<details><summary>查看这条训练对话的 JSON</summary><pre id="raw"></pre></details></div>
<small>仅展示训练示范。放大坐标相对整张原图，以 0 到 1000 表示。验证题、测试题和 RL 候选题均未嵌入页面。</small>
</main><script type="application/json" id="payload">__DATA__</script>
<script>
const $=id=>document.getElementById(id),{rows,ops,tools,prefix}=JSON.parse($('payload').textContent);
const root='../../data/public-cache/chart_mix_v2/',src=new Map();
for(const t of rows){if(!src.has(t.s))src.set(t.s,[]);src.get(t.s).push(t)}
for(const [k,v] of Object.entries(ops))$('op').add(new Option(v,k));
$('stat').textContent=rows.length.toLocaleString()+' 条示范　·　'+src.size.toLocaleString()+' 张图';
let pool=rows,pos=0,level=3;
function path(h){return 'views/'+h.slice(0,2)+'/'+h+'.png'}
function img(url,alt){const a=new Image();a.src=root+url;a.alt=alt;return a}
function transcript(t){
 const messages=[{role:'user',content:[{type:'image',image:path(t.v[0])},{type:'text',text:prefix+t.q}]}];
 for(let j=0;j<t.b.length;j++){messages.push({role:'assistant',content:'',tool_calls:[{type:'function',function:{name:'zoom',arguments:{bbox_2d:t.b[j]}}}]});
 messages.push({role:'tool',content:[{type:'image',image:path(t.v[j+1])}]})}
 messages.push({role:'assistant',content:t.a});return JSON.stringify({id:t.id,tools,messages},null,2)
}
function jump(t){if(!pool.includes(t)){clear();pool=rows}pos=pool.indexOf(t);level=3;draw()}
function draw(){
 const t=pool[pos],active=!!t;
 $('holder').hidden=!active;$('where').textContent=active?(pos+1).toLocaleString()+' / '+pool.length.toLocaleString():'没有匹配的示范';
 for(const id of ['prev','next','random'])$(id).disabled=!active;
 if(!active)return;
 const sib=src.get(t.s),pair=sib.find(a=>a!==t&&a.p&&a.p===t.p);
 $('partner').hidden=!pair;$('partner').onclick=()=>jump(pair);
 $('key').textContent=t.s+'　/　'+sib.length+' 道同图问题';$('siblings').replaceChildren();
 for(const s of sib){const btn=document.createElement('button');btn.textContent=ops[s.o];btn.title=s.q;btn.onclick=()=>jump(s);if(t===s)btn.className='active';$('siblings').append(btn)}
 const n=t.b.length;
 $('tag').textContent=(t.origin==='human'?'人工原题':t.origin==='augmented'?'机器原题':'标注构题')+'　/　'+(n?'放大 '+n+' 次':'直接回答');
 $('question').textContent=t.q;$('views').replaceChildren();$('chart').replaceChildren(img('sources/'+t.s+'.png','完整图表'));
 for(let j=0;j<=Math.min(n,level);j++){
  const f=document.createElement('figure'),cap=document.createElement('figcaption');
  cap.textContent=j?'第 '+j+' 次放大　'+t.b[j-1].join(', '):'初始预览　·　长边 384 像素';
  f.append(cap,img(path(t.v[j]),cap.textContent));$('views').append(f);
  if(j){const [x,y,X,Y]=t.b[j-1],box=document.createElement('span');Object.assign(box.style,{left:x/10+'%',top:y/10+'%',width:(X-x)/10+'%',height:(Y-y)/10+'%'});$('chart').append(box)}
 }
 $('step').disabled=level>n;$('step').textContent=level>=n?'显示答案':'查看第 '+(level+1)+' 次放大';
 $('answer').textContent=level>n?'标准答案　'+t.a:'';
 $('explain').textContent=level>n?t.note:'';$('raw').textContent=transcript(t)
}
function clear(){for(const k of ['op','type','calls','find'])$(k).value=''}
function filter(){
 const q=$('find').value.toLowerCase().trim(),op=$('op').value,c=$('calls').value,k=$('type').value;
 pool=rows.filter(t=>(!op||t.o===op)&&(!c||Number(c)===t.b.length)&&(!k||k===t.g)&&(!q||(t.id+' '+t.q+' '+t.a).toLowerCase().includes(q)));
 pos=0;level=3;draw()
}
for(const k of ['op','type','calls','find'])$(k).oninput=filter;
$('first').onclick=()=>{clear();filter()};$('prev').onclick=()=>{pos=(pos+pool.length-1)%pool.length;level=3;draw()};
$('next').onclick=()=>{pos=(pos+1)%pool.length;level=3;draw()};$('random').onclick=()=>{pos=Math.floor(Math.random()*pool.length);level=3;draw()};
$('step').onclick=()=>{level++;draw()};$('all').onclick=()=>{level=3;draw()};$('reset').onclick=()=>{level=0;draw()};draw();
</script></body></html>"""

def note(t):
    op=t["op"];e=t["support"]
    if op in ("sum","difference"):
        a,b=e["operands"]
        return f'{a["label"]} → {a["value"]}　/　{b["label"]} → {b["value"]}　·　'+("相加" if op=="sum" else "取差的绝对值")
    if op in ("rank_label","rank_value"):return f'{e["label"]}　→　{e["number"]}　·　'+("查看名称或年份" if op=="rank_label" else "查看柱子末端的数值")
    if op in ("color","legend"):return e["label"]+"　↔　"+e["color"]
    if op in ("series","compare"):return "　/　".join(str(a)+" → "+str(b) for a,b in zip(e["labels"],e["values"]))
    if op=="lookup":return "先确认标出的数值，再读取对应的标签。"
    return ""

def main():
    m=locked()
    DEST.mkdir(exist_ok=True,parents=True)
    demos=read(ROOT/"private/train.jsonl")
    records={r["id"]:r for r in read(ROOT/"train.jsonl")}
    prefix=None
    rows=[]
    for t in demos:
        r=records[t["id"]]
        msg=r["messages"];q=msg[0]["content"][1]["text"]
        if prefix is None:prefix=q.removesuffix(t["question"])
        assert q==prefix+t["question"] and r["tools"]==real.TOOLS["box"]
        paths=[Path(z["content"][0]["image"]).stem for z in msg if z["role"] in ("user","tool")]
        rows.append(dict(id=t["id"],s=t["source"],o=t["op"],p=t["pair"],v=paths,b=t["boxes"],
                         g=t["group"],q=t["question"],a=t["answer"],note=note(t),
                         origin=t["support"].get("origin","program")))
    rows.sort(key=lambda r:r["s"]!="two_col_100122")
    assert rows[0]["o"]=="rank_label" and rows[0]["p"]==rows[1]["p"]
    data=json.dumps(dict(rows=rows,ops=OPS,prefix=prefix,tools=real.TOOLS["box"]),separators=(",",":"),
                    ensure_ascii=False).replace("<","\\u003c")
    (DEST/"examples.html").write_text(PAGE.replace("__DATA__",data),encoding="utf-8")
    table=[]
    for op,label in OPS.items():
        part=[e for e in demos if e["op"]==op]
        counts=Counter(len(t["boxes"]) for t in part)
        table.append(dict(task=op,name=label,images=len({e["source"] for e in part}),
                    direct=counts[0],one=counts[1],two=counts[2],
                    **{s:m["mixed"][s]["ops"][op] for s in ("train","dev","test")}))
    csvout(DEST/"tasks.csv",table)
    print(len(rows),"verified training demonstrations",len(data))

if __name__=="__main__":main()
