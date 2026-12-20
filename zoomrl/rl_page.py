"""Portable HTML, deterministic SVG figures and trace pages. Uses private local assets only."""
from pathlib import Path
import base64,csv,json,html
from .rl_gate import BASE,get
from .rl_core import fingerprint
from .rl_eval import DEST

R=Path("reports")
def rows(path):
    with path.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))

COLORS={"A":"#3364ae","B":"#c05526","base":"#387760"}
def line_chart(title,field,dev,baseline):
    points={arm:[(0,baseline)]+[(int(r["step"]),float(r[field])*100/float(r["n"])) for r in dev if r["run"]==arm] for arm in "AB"}
    ceiling=max(15,5*(1+int(max(y for a in points.values() for _,y in a)//5)))
    x=lambda n:46+n*2.45
    y=lambda k:233-176*k/ceiling
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 570 275" font-family="sans-serif" font-size="12" fill="#42544c" role="img"><title>{title}</title>',
         f'<text x="12" y="24" fill="#1e3a31" font-size="16" font-weight="bold">{title}</text>']
    for j in range(6):
        v=ceiling*j/5
        out.append(f'<path stroke="#dbe3db" d="M46 {y(v)}H536"/><text x="40" y="{y(v)+4}" text-anchor="end">{v:g}%</text>')
    for n in range(0,201,25):
        out.append(f'<text x="{x(n)}" y="254" text-anchor="middle">{n}</text>')
    for i,(arm,pts) in enumerate(points.items()):
        color=COLORS[arm]
        coords=" ".join(f"{x(n)},{y(v)}" for n,v in pts)
        out.append(f'<text x="{333+i*120}" y="24" fill="{color}">● {arm} {["只奖正确","扣调用费"][i]}</text>')
        out.append(f'<polyline stroke="{color}" stroke-width="2.4" fill="none" points="{coords}"/>')
        for n,v in pts:
            out.append(f'<circle cx="{x(n)}" cy="{y(v)}" r="4" fill="{color}"><title>{arm} · {n} 步 · {v:.2f}%</title></circle>')
    return "".join(out)+"</svg>"

LABEL={"base.preview":"基座直答","base.free":"基座自主","A.free":"A 自主","B.free":"B 自主",
       "B.preview":"B 禁用","B.forced":"B 强制","B.high":"B 清晰全图","B.random":"B 随机","B.oracle":"B 人工框","B.wrong":"B 错误框"}
def bars(data):
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 343" font-family="sans-serif" font-size="14" fill="#253c33"><title>内部测试集，正确率与平均处理视觉 token</title>']
    for x,s in ((12,"300 题"),(160,"正确率"),(520,"平均处理视觉 token")):
        out.append(f'<text x="{x}" y="24" font-weight="bold">{s}</text>')
    maxv=max(t["visual"] for t in data)
    maxa=max(t["accuracy"] for t in data)
    for i,t in enumerate(data):
        key=t["condition"]
        c=COLORS[key.split(".")[0]]
        y=50+i*37
        out.append(f'<text y="{y+10}" x="12">{LABEL[key]}</text>')
        for x,w,s in [(160,230*t["accuracy"]/maxa,f'{100*t["accuracy"]:.2f}%'),(520,235*t["visual"]/maxv,f'{t["visual"]:.1f}')]:
            out.append(f'<rect x="{x}" y="{y-4}" width="{w}" height="17" rx="3" fill="{c}"/><text x="{x+w+9}" y="{y+10}">{s}</text>')
    return "".join(out)+"</svg>"

def build():
    result=get(R/"metrics.json")
    dev=rows(R/"validation.csv")
    signals=get(BASE/"extra-gallery.json" if (BASE/"extra-gallery.json").exists() else BASE/"gallery.json")
    train=signals["train"]
    table=result["table"]
    selected=[t for t in table if t["n"]==300 and t["split"]=="test"]
    baseline=next(r for r in rows(R/"full-v1"/"splits.csv") if r["split"]=="validation")
    figures={"accuracy":line_chart("验证集正确率","ok",dev,int(baseline["greedy"])/1.5),
             "calls":line_chart("验证集调用率","calls",dev,int(baseline["greedy_call"])/1.5),
             "cost":bars(selected)}
    for k,s in figures.items(): (R/(k+".svg")).write_text(s)
    def src(path):return "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()
    for i,item in signals["entries"].items():
        folder=BASE/("extra-views" if item.get("extra") else "views")/i
        item["preview"]=src(folder/"preview.png")
        for k,r in item["rows"].items():
            if r["call"]: r["crop"]=src(folder/(k+".png"))
    chosen=next(r for r in signals["entries"][train]["rows"].values() if "audit_prompt_ids" in r["turns"][0])
    marks=[]
    for idx,t in enumerate(chosen["turns"]):
        n=t["input_tokens"]
        p=t["generated"]
        marks.append(f'<div class="strip"><span style="flex:{n}"></span><b style="flex:{p}"></b></div>'
           f'<p>第 {idx+1} 轮 · 灰色 {n} 个上下文 token，含 {t["visual"]} 个图像 token · 橙色 {p} 个模型输出 token</p>')
    payload=json.dumps(dict(**signals,table=table,early=get(BASE/"early"/"metrics.json")["table"],
                    labels=LABEL),ensure_ascii=False).replace("<",r"\u003c")
    page=(TEMPLATE.replace("STYLECHART",figures["accuracy"]+figures["calls"]).replace("BARCHART",figures["cost"])
          .replace("MARKS","".join(marks)).replace("PAYLOAD",payload))
    (R/"replay.html").write_text(page)
    print("replay",len(page),fingerprint(R/"replay.html"))

TEMPLATE="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>何时值得再看一眼 · 实验回放</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#173a32;background:#f3f5ef;font:16px/1.65 system-ui,"PingFang SC",sans-serif}
main{max-width:1110px;margin:auto;padding:30px 22px 60px}nav{display:flex;flex-wrap:wrap;gap:17px;font-weight:600}
a{color:#126d58}h1{font-size:clamp(32px,5.4vw,60px);letter-spacing:-.035em;line-height:1.2;margin:15px 0}
header{margin:42px 0 30px}small,.hint{color:#536b65}p{margin:8px 0 14px}h2{margin:0 0 14px;font-size:24px}
section{background:#fff;border:1px solid #d6e2d9;border-radius:15px;padding:22px;margin:18px 0}
.row{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}.fit{overflow-x:auto}
svg{width:100%;height:auto}button,select{background:#fff;border:1px solid #c1d1cb;border-radius:8px;color:#1a4839;font:inherit;padding:7px 12px;max-width:100%;margin:2px 3px 4px 0;cursor:pointer}
button[aria-pressed=true]{background:#185642;border-color:#185642;color:white}button:disabled{cursor:default;opacity:.5}
table{border-collapse:collapse;font-size:14px;width:100%;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:9px 11px;border-bottom:1px solid #edf0e9}th{color:#50635c;font-size:13px}td:first-child,th:first-child{text-align:left}
.accent{color:#a34417;font-weight:700}figure{margin:12px 0}figcaption{font-size:14px;margin-top:7px}
.photo{display:grid;place-items:center;background:#f3f6f4;min-height:260px;padding:12px;border-radius:10px}
.wrap{position:relative;max-width:100%}.wrap img{display:block;width:100%;height:auto}.roi{position:absolute;outline:2px solid #ff5613;box-shadow:0 0 0 1px white inset}
#crop img{max-width:100%;object-fit:contain}#question{font-size:21px;font-weight:600}
pre{background:#152f28;color:#d7f7e8;padding:15px;overflow:auto;border-radius:9px;font-size:13px;white-space:pre-wrap;word-break:break-word}
.strip{width:100%;display:flex;height:16px;border-radius:4px;overflow:hidden}.strip span{background:#cfdad6}.strip b{background:#d76020;min-width:2px}
#trace{border-left:4px solid #ba5622;padding:10px 14px;background:#fff6ed}
@media(max-width:700px){main{padding:16px 10px}.row{grid-template-columns:1fr}section{padding:15px}header{margin:28px 4px}.photo{min-height:100px}}
</style></head><body><main>
<nav><a href="#episodes">真实回放</a><a href="#group">组内优势</a><a href="#curve">验证曲线</a><a href="#table">对照实验</a></nav>
<header><small>Qwen3-VL-4B-Instruct　/　VisualProbe　/　在线 GRPO</small><h1>何时值得再看一眼？</h1>
<p>先看长边 384 的预览。模型可以直接作答，也可以画一个框，从原始照片取回一次高清局部。</p></header>
<section id="episodes"><h2>01　跟着模型走一遍</h2>
<div id="choices"></div><div id="question"></div>
<select aria-label="选择同一题的策略" id="mode"></select><span id="id" class="hint"></span>
<div class="row"><figure><div class="photo"><div class="wrap"><img id="view" alt="模型预览"><div id="box" class="roi"></div></div></div><figcaption>初始预览 · 橙框只用于事后展示</figcaption></figure>
<figure><div id="crop" class="photo"></div><figcaption>环境观测 · 从高清原图裁剪</figcaption></figure></div>
<div id="stages"></div><div id="trace" aria-live="polite"></div>
<details><summary>查看各轮原始输出与 token 数</summary><pre id="raw"></pre></details>
<small>案例按固定顺序取每类第一题。同一题可能属于多个类别。人工框和错误框由环境给出。</small></section>
<section id="group"><h2>02　同一题的四次尝试</h2><p>主实验 B 的动作梯度核验组。选取任意一行回放，每条轨迹都独立从初始预览开始。</p>
<div id="draws" class="fit"></div><p id="formula"></p><h3>有梯度的画框样本</h3>MARKS
<small>第二轮重新拼接历史，已在第一轮计分的动作在第二轮上下文里掩码。图片仍然影响模型的预测。</small></section>
<section id="curve"><h2>03　训练期间发生了什么</h2><div class="row">STYLECHART</div><p class="hint">横轴为采样批次。0 为此前 150 道验证题的基座贪心结果。每组单独训练，均从原始权重开始。</p></section>
<section id="table"><h2>04　正确率与观察成本</h2>BARCHART
<div id="tabs"></div><div id="values" class="fit"></div>
<p class="hint">随机对照取 1,000 个分配种子的均值。人工框和错误框只在有标注的题上比较。视觉成本计入第二轮重读预览。补充实验单列第 25 步。</p></section>
<footer>独立个人研究 · 数据来自 Mini-o3 / VisualProbe_train 与 YXNiu / Human-Search-Traces · 仅供本地学习</footer>
</main><script type="application/json" id="data">PAYLOAD</script><script>
const d=JSON.parse(document.getElementById("data").textContent),$=id=>document.getElementById(id);
let key=d.train,mode="train.0",stage=0,cat="train";
const names={train:"训练实例",direct:"B 直答正确",rescue:"B 放大救回",regress:"B 放大后转错",zoom_error:"B 放大仍错",miss:"B 框偏离",hit_error:"B 命中读错",oracle_gain:"B 人工框增益",invalid:"B 无效输出",A_success:"A 放大答对",A_miss:"A 框偏离",A_hiterror:"A 命中读错",A_wrong:"A 放大仍错",E_rescue:"B25 放大救回",E_regress:"B25 放大后转错",E_miss:"B25 框偏离",E_hiterror:"B25 命中读错"};
function btn(el,title,active,fn,off=false){let b=document.createElement("button");b.textContent=title;b.disabled=off;b.setAttribute("aria-pressed",String(active));b.onclick=fn;el.append(b)}
function label(k){return d.labels[k]||(k.startsWith("B25.")?k:null)||("尝试 "+(Number(k.split(".")[1])+1))}
function fmt(x,n=2){return x==null?"—":Number(x).toFixed(n)}
function show(){
 const item=d.entries[key],r=item.rows[mode],t=item.task,c=r.call;
 $("choices").replaceChildren();
 for(const [k,name] of Object.entries(names)){const ids=k=="train"?[d.train]:d.cases[k];btn($("choices"),name+(k=="train"?"":" · "+ids.length),k===cat,()=>{key=ids[0];cat=k;mode=k==="train"?"train.0":k==="oracle_gain"?"B.oracle":k.startsWith("A_")?"A.free":k.startsWith("E_")?"B25.free":"B.free";stage=0;show()},!ids.length)}
 $("question").textContent=t.question;$("id").textContent=key;$("mode").replaceChildren();
 for(const k in item.rows)$("mode").add(new Option(label(k),k,false,k===mode));
 $("view").src=item.preview;$("box").hidden=!c||stage<1;
 if(c&&stage>0){let [x,y,X,Y]=c.rect;Object.assign($("box").style,{left:100*x/t.width+"%",top:100*y/t.height+"%",width:100*(X-x)/t.width+"%",height:100*(Y-y)/t.height+"%"})}
 $("crop").replaceChildren();if(c&&stage>=2){let img=new Image();img.src=r.crop;img.alt="工具回传的局部图";$("crop").append(img)}else $("crop").textContent=stage===0?"模型还没有行动":c?"等待环境返回图片":"本轮没有返回图片";
 $("stages").replaceChildren();for(let i=0;i<4;i++)btn($("stages"),["1 看题","2 决策","3 观测","4 评分"][i],i===stage,()=>{stage=i;show()});
 $("trace").textContent=stage===0?"你会直接回答，还是放大局部？":stage===1?(c?("放大坐标 ["+c.args.bbox_2d.join(", ")+"]"):"无工具调用") :stage===2?(c?"模型收到新的局部图，接下来只能回答。":"本题没有额外观测。"):"模型输出 "+(r.pred??"无有效终答")+"　标准答案 "+t.answer+"　"+(r.correct?"答对":r.reason==="answer"?"答错":"无效 · "+r.reason)+"　B 奖励 "+fmt(r.reason!=="answer"?-.25:Number(r.correct)-.1*Number(!!c));
 $("raw").textContent=r.turns.map((z,i)=>"第 "+(i+1)+" 轮　输入 "+z.input_tokens+"　视觉 "+z.visual+"　生成 "+z.generated+String.fromCharCode(10)+z.text).join(String.fromCharCode(10,10))
}

function grid(el,heads,lines){el.replaceChildren();const table=document.createElement("table");el.append(table);[heads,...lines].forEach((row,i)=>{const tr=table.insertRow();row.forEach(v=>{let cell=document.createElement(i?"td":"th");if(v instanceof Node)cell.appendChild(v);else cell.textContent=v;tr.appendChild(cell)})})}
$("mode").onchange=e=>{mode=e.target.value;stage=0;show()};
let draws=Object.values(d.entries[d.train].rows);
grid($("draws"),["尝试","动作","答案","奖励","优势","生成长度","损失分量"],draws.map(r=>{
 let b=document.createElement("button");b.textContent="回放 "+(r.draw+1);b.onclick=()=>{key=d.train;mode="train."+r.draw;cat="train";stage=3;show();location.hash="episodes"};
 return [b,r.call?"画框":"无调用",r.pred??"无效",fmt(r.reward),fmt(r.adv,5),r.length,fmt(r.turns.reduce((s,t)=>s+(t.surrogate||0),0),6)]}));
$("formula").textContent="第 "+d.step+" 步 · 组均值 "+fmt(draws[0].mean,4)+"，样本标准差 "+fmt(draws[0].std,4)+"。优势 = (奖励 − 组均值) ÷ (样本标准差 + 0.0001)。";
function table(k){
 $("tabs").replaceChildren();["内部测试","清晰度变化","补充 B25"].forEach((t,i)=>btn($("tabs"),t,k===i,()=>table(i)));
 let a=k===2?d.early:d.table.filter(r=>r.split===(k===1?"ood":"test"));
 grid($("values"),["条件","题量","正确率","调用率","无效率","新增视觉","实际处理","生成","P50 ms"],a.map(t=>[d.labels[t.condition]||t.condition,t.n,fmt(100*t.accuracy)+"%",fmt(100*t.call_rate)+"%",fmt(100*t.invalid_rate)+"%",fmt(t.unique_visual,1),fmt(t.visual,1),fmt(t.generated,1),fmt(t.p50_ms,0)]))
}
show();table(0);
</script></body></html>"""

if __name__=="__main__": build()
