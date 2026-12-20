"""Offline training split explorer. Use relative files, no server or web requests."""
import json
from pathlib import Path
from .sft_io import ROOT,read
from . import real

OUT=Path("reports/chart_sft")
PAGE="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>图表中的两处证据 · 训练集浏览</title>
<style>
*{box-sizing:border-box}body{background:#f6f6f0;color:#183433;font:16px/1.62 system-ui,sans-serif;margin:0}
main{max-width:1200px;margin:auto;padding:32px 22px 60px}header,nav,.flex{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:2px solid #163c37;padding-bottom:20px}h1{margin:0;font-size:clamp(25px,4vw,38px);letter-spacing:-.025em}
small,.sub{font-size:14px;color:#4c6868}strong{font-weight:650}nav{padding:20px 0}
button,select,input{font:inherit;color:inherit;background:white;border:1px solid #bfcfcc;border-radius:9px;padding:7px 12px}
input{min-width:120px;flex:1}button,select,summary{cursor:pointer}button:hover{border-color:#146d61}button:disabled{opacity:.4;cursor:default}
button.primary{background:#126454;color:white}a{color:#106252}article,details{background:white;border:1px solid #d7ded7;border-radius:16px;padding:20px;margin:12px 0}
h2{font-size:22px;line-height:1.4;margin:.45em 0}#cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px;margin:18px 0}
figure{margin:0;padding:14px;background:#f7f8f5;border-radius:12px}figure img{display:block;max-width:100%;height:255px;object-fit:contain;margin:auto}
figcaption{font-size:14px;padding-bottom:10px;font-weight:600}code,pre{font:13px/1.55 ui-monospace,monospace;overflow-wrap:anywhere;white-space:pre-wrap}
figure code{display:block;color:#386664;margin-top:8px}#ans{font-size:24px;font-weight:bold;color:#0d5949}#chart{position:relative;width:fit-content;max-width:100%;margin:18px auto}
#chart img{display:block;max-width:100%;max-height:80vh}#chart span{position:absolute;border:3px solid #c45409}
#chart span+span{border-color:#078875}summary{font-weight:600}#num{font-variant-numeric:tabular-nums}
</style>
<main>
<header><div><small>CHARTQA　/　QWEN3-VL-4B　/　SFT</small><h1>图表中的两处证据</h1></div><div id="stat"></div></header>
<p>这里只展示训练集。可以先看模型收到的小图，再一步步查看示范中的工具返回。图框和算式供核对使用，训练对话里只会传入图片、问题、工具调用和最终答案。</p>
<nav>
<select aria-label="放大次数" id="calls"><option value="">全部调用次数</option><option value="2">放大两次</option><option value="1">放大一次</option><option value="0">直接回答</option></select>
<select aria-label="题型" id="op"><option value="">全部题型</option><option value="sum">求和</option><option value="difference">求差</option><option value="read">读数</option><option value="count">计数</option></select>
<input id="q" aria-label="筛选题目" placeholder="搜索年份、类别或样本编号">
<button id="prev">上一题</button><button id="next">下一题</button><button id="random">随机一题</button></nav>
<div class="sub" id="num"></div>
<article id="case">
<div class="sub" id="meta"></div><h2 id="question"></h2><div id="cards"></div>
<div class="flex"><button id="step" class="primary">下一步</button><button id="show">展开全部</button><button id="reset">重新看</button>
<span id="ans"></span></div><div id="calc" class="sub"></div></article>
<div id="extra">
<details><summary>查看原图和全部放大框</summary><div class="sub">橙色是第一处，绿色是第二处。两次坐标都相对完整原图，范围为 0 到 1000。</div><div id="chart"></div></details>
<details><summary>查看这条数据的完整 JSON</summary><pre id="raw"></pre></details>
</div>
<p class="sub">问题、放大框和答案由规则生成。预览和局部图来自实际 zoom 工具。数字区域检测使用图像像素和原始标注，原始图表可能含有难以辨认的标签。</p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
const el=id=>document.getElementById(id), {tasks,prefix,tools}=JSON.parse(el("data").textContent);
const base="../../data/public-cache/chart_sft_v1/",labels={sum:"求和",difference:"求差",read:"读数",count:"计数"};
el("stat").textContent=tasks.length.toLocaleString()+" 条示范  ·  "+new Set(tasks.map(t=>t.source)).size.toLocaleString()+" 张训练图";
let list=tasks,index=0,stage=0;
function link(k){return "views/"+k.slice(0,2)+"/"+k+".png"}
function draw(){
 const t=list[index];el("case").hidden=el("extra").hidden=!t;
 el("num").textContent=t?(index+1).toLocaleString()+" / "+list.length.toLocaleString():"没有匹配项，请调整筛选条件";
 for(const id of ["prev","next","random"])el(id).disabled=!t;
 if(!t)return;
 const n=t.boxes.length,done=stage>n;
 el("question").textContent=t.question;el("meta").textContent=t.id+"　·　"+labels[t.op]+"　·　"+(n?"放大 "+n+" 次":"直接回答");
 const cards=el("cards");cards.replaceChildren();
 for(let j=0;j<=Math.min(n,stage);j++){
  const fig=document.createElement("figure"),cap=document.createElement("figcaption"),im=new Image(),foot=document.createElement("code");
  cap.textContent=j?"第 "+j+" 次放大　·　工具返回":"初始预览　·　用户输入";
  im.alt=cap.textContent;im.src=base+link(t.images[j]);
  foot.textContent=j?"zoom("+JSON.stringify(t.boxes[j])+")":"长边 384 像素";
  fig.append(cap,im,foot);cards.append(fig);
 }
 el("step").textContent=stage<n?"执行第 "+(stage+1)+" 次放大":"显示答案";
 el("step").disabled=el("show").disabled=done;
 el("ans").textContent=done?"答案　"+t.answer:"";
 let note=t.values.map(([label,value])=>label+" → "+value).join("　 /　 ");
 if(n===0)note="逐一统计可见的柱子";
 if(t.values.length===2){const [a,b]=t.values.map(v=>v[1]);note+="　　 "+(t.op==="sum"?a+" + "+b:"|"+a+" − "+b+"|")+" = "+t.answer}
 el("calc").textContent=done?note:"";
}
function inspect(){
 const t=list[index];if(!t)return;
 const target=el("chart");target.replaceChildren();
 if(target.parentElement.open){
  const im=new Image();im.src=base+"sources/"+t.source+".png";im.alt="完整原图";target.append(im);
  for(const [x,y,X,Y] of t.boxes){const box=document.createElement("span");
   Object.assign(box.style,{left:x/10+"%",top:y/10+"%",width:(X-x)/10+"%",height:(Y-y)/10+"%"});target.append(box)}
 }
 const messages=[{role:"user",content:[{type:"image",image:link(t.images[0])},{type:"text",text:prefix+t.question}]}];
 t.boxes.forEach((bbox_2d,i)=>messages.push({role:"assistant",content:"",tool_calls:[{type:"function",function:{name:"zoom",arguments:{bbox_2d}}}]},
 {role:"tool",content:[{type:"image",image:link(t.images[i+1])}]}));
 messages.push({role:"assistant",content:t.answer});
 el("raw").textContent=JSON.stringify({id:t.id,tools,messages},null,2);
}
function go(i){index=list.length?(i+list.length)%list.length:0;stage=0;draw();inspect()}
function filter(){
 const key=el("q").value.trim().toLowerCase(),c=el("calls").value,k=el("op").value;
 list=tasks.filter(t=>(c===""||t.boxes.length===Number(c))&&(!k||k===t.op)&&(!key||(t.id+" "+t.question).toLowerCase().includes(key)));
 go(0)
}
for(const key of ["calls","op","q"])el(key).oninput=filter;
el("prev").onclick=()=>go(index-1);el("next").onclick=()=>go(index+1);el("random").onclick=()=>go(Math.floor(Math.random()*list.length));
el("step").onclick=()=>{stage++;draw()};el("show").onclick=()=>{stage=3;draw()};el("reset").onclick=()=>go(index);
el("chart").parentElement.ontoggle=inspect;go(0)
</script></html>"""

def render():
    evidence={t["id"]:t for t in read(ROOT/"evidence.jsonl") if t["split"]=="train"}
    tasks=[]
    prefix=None
    for row in read(ROOT/"train.jsonl"):
        t=evidence[row["id"]]
        q=row["messages"][0]["content"][1]["text"]
        if prefix is None:prefix=q.removesuffix(t["question"])
        if q!=prefix+t["question"] or row["tools"]!=real.TOOLS["box"]:raise ValueError(t["id"])
        images=[Path(m["content"][0]["image"]).stem for m in row["messages"] if m["role"] in ("user","tool")]
        tasks.append(dict(id=t["id"],source=t["source"],op=t["op"],question=t["question"],
                          answer=t["answer"],boxes=t["boxes"],images=images,
                          values=[[p["label"],p["value"]] for p in t["points"]]))
    first=next(t for t in tasks if len(t["boxes"])==2 and t["op"]=="difference" and
               all(label.isdigit() and len(label)==4 for label,_ in t["values"]))
    tasks.remove(first)
    tasks.insert(0,first)
    payload=json.dumps(dict(tasks=tasks,prefix=prefix,tools=real.TOOLS["box"]),ensure_ascii=False,
                       separators=(",",":")).replace("<","\\u003c")
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"examples.html").write_text(PAGE.replace("__DATA__",payload),encoding="utf-8")
    print("TRAIN",len(tasks),first["id"],first["values"],first["question"],first["answer"])
if __name__=="__main__":render()
