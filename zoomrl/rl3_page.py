"""Learning report with offline trajectory comparisons for matched F50/F200 cases."""
import base64,json,csv,statistics,hashlib
from pathlib import Path
from .rl3 import BASE,SEEDS,PLAN,folder,before,get,fingerprint
from .rl3_eval import LOCK
from .rl3_stats import contrast
from .rl_metrics import csvout

OUT=Path("reports/rl3")
COLORS=["#037661","#445aa9","#bf5627"]

def graph(dev,title,key):
    z=[f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title}" viewBox="0 0 650 330" font-family="system-ui,sans-serif" font-size="13" fill="#183536">',
        '<rect x="0" y="0" width="650" height="330" rx="12" fill="#fafbf8"/>',
        f'<text x="20" y="34" font-size="17" font-weight="bold">{title}</text>']
    x=lambda n:58+(n-25)*3.13
    y=lambda a:268-a*180/upper
    available=[r[key] for r in dev if r[key] is not None]
    upper=max(.25,min(1.,.25*(1+int(max(available,default=0)*4))))
    for i in range(6):
        val=upper*i/5
        z.append(f'<path d="M58 {y(val)}H606" stroke="#d2dfdf"/><text x="48" text-anchor="end" y="{y(val)+4}">{100*val:.0f}%</text>')
    for n in range(25,201,25):
        z.append(f'<text text-anchor="middle" x="{x(n)}" y="292">{n}</text>')
    z.append(f'<path d="M{x(50)} 73V268" stroke="#91a2a0" stroke-dasharray="4 5"/><text x="{x(50)}" y="66" text-anchor="middle">续训起点</text>')
    for index,seed in enumerate(SEEDS):
        color=COLORS[index]
        z.append(f'<text x="{351+index*94}" y="34" fill="{color}">● {seed}</text>')
        previous=None
        for r in [t for t in dev if t["seed"]==seed]:
            v=r[key]
            if v is None:
                previous=None
                continue
            pair=f'{x(r["step"])} {y(v)}'
            if previous:z.append(f'<path d="M{previous}L{pair}" stroke="{color}" stroke-width="2.3" fill="none"/>')
            z.append(f'<circle cx="{x(r["step"])}" cy="{y(v)}" r="4.1" fill="{color}"><title>{seed} · {r["step"]} 批 · {v*100:.1f}%</title></circle>')
            previous=pair
    return "".join(z)+'<text x="328" y="317" text-anchor="middle">采样批次</text></svg>'

def embed():
    g=BASE/"gallery"
    examples=get(g/"examples.json")
    assets={}
    def add(p):
        key=fingerprint(p)
        if key not in assets:assets[key]="data:image/png;base64,"+base64.b64encode(p.read_bytes()).decode()
        return key
    from PIL import Image
    for item in examples:
        t=item["task"]
        d=g/t["sample_id"]
        item["preview"]=add(d/"preview.png")
        for mode,r in item["modes"].items():
            if r["call"]:
                p=d/f'{item["seed"]}-{mode}.png'
                with Image.open(p) as im:
                    assert hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()==r["call"]["crop_sha256"]
                r["photo"]=add(p)
    return dict(examples=examples,assets=assets)

def make():
    d=get(OUT/"summary.json")
    charts=[]
    for title,key in [("自主回答正确率","accuracy"),("工具调用率","call_rate"),("有标注的调用中命中率","hit_rate"),("命中后读对率","read_rate")]:
        fig=graph(d["dev"],title,key)
        (OUT/(key+".svg")).write_text(fig)
        charts.append(fig)
    payload=embed()
    payload["results"]=d["results"]
    payload["intervals"]=d["intervals"]
    html=PAGE.replace("CHARTS","".join(charts)).replace("PAYLOAD",json.dumps(payload,ensure_ascii=False).replace("<",r"\u003c"))
    (OUT/"replay.html").write_text(html)
    print("examples",len(payload["examples"]),"images",len(payload["assets"]),"bytes",len(html.encode()))
    paths=[*Path("zoomrl").glob("rl3*.py"),*Path("scripts").glob("rl3*"),Path("tests/test_rl3.py"),
           Path("scripts/check_rl3_replay.cjs"),OUT/"summary.json",BASE/"gallery/examples.json",
           PLAN,*BASE.glob("*.jsonl"),*BASE.glob("eval/*.json"),*OUT.glob("*.csv"),*OUT.glob("*.svg"),OUT/"replay.html"]
    for seed in SEEDS:
        root=folder(seed)
        state=get(root/"last.json")
        opt=root/state["optimizer"]
        assert fingerprint(opt)==state["opt_hash"]
        paths.extend([opt,root/"last.json",*root.glob("s*/adapter_model.safetensors")])
        for weight in root.glob("s*/adapter_model.safetensors"):
            assert fingerprint(weight)==get(weight.parent/"step.json")["hash"]
    (OUT/"checksums.txt").write_text("".join(f"{fingerprint(p)}  {p}\n" for p in sorted(paths)))
    with Path("runs/cost.csv").open(encoding="utf-8-sig") as f:
        historic=[r for r in csv.DictReader(f) if not r["job"].startswith("rl3/")]
    with (OUT/"duration.csv").open(encoding="utf-8-sig") as f:
        added=[dict(job="rl3/"+r["job"],instance="A100-SXM4-40GB x1",process_start=r["start"],
                process_end=r["end"],measured_s=r["wall_s"],source="reports/rl3/duration.csv",
                status="未接入账单") for r in csv.DictReader(f)]
    csvout(Path("runs/cost.csv"),historic+added)

PAGE="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>全错免扣 · 第 50 批与第 200 批</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4ef;font:16px/1.6 system-ui,sans-serif;color:#173937}main{max-width:1100px;margin:auto;padding:34px 18px}
section{margin:20px 0;background:white;border-radius:14px;border:1px solid #dae2db;padding:22px}
h1,h2,h3{line-height:1.3;margin:8px 0 16px}h1{letter-spacing:-1px;font-size:clamp(25px,4vw,42px)}p{margin:10px 0}small,.hint{color:#47635c}
.row{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}svg{width:100%}button,select{background:#fff;color:#173937;border:1px solid #9bb6ac;max-width:100%;font:inherit;border-radius:8px;padding:7px 13px;margin:5px 6px 5px 0;cursor:pointer}button.active{background:#095c4c;color:white}
#q{font-weight:600;font-size:20px}.preview{display:grid;place-items:center;background:#f5f7f4;padding:12px;margin-top:10px;min-height:215px}
#photo{max-width:100%;position:relative}img{display:block;max-width:100%}#rect{outline:3px solid #e3501a;box-shadow:inset 0 0 0 1px white;position:absolute}
pre{white-space:pre-wrap;word-break:break-word;font-size:13px;padding:12px;background:#163734;color:#f6fcf9;border-radius:8px}
#verdict{background:#eaf4ed;border-left:4px solid #07765e;padding:10px 14px}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}td,th{padding:8px 11px;border-bottom:1px solid #e3e9e4}td:first-child,th:first-child{text-align:left}.scroll{overflow-x:auto}
@media(max-width:700px){.row{grid-template-columns:1fr}main{padding:18px 10px}section{padding:13px}}
</style><main>
<small>Qwen3-VL-4B-Instruct　/　VisualProbe　/　F 组续训</small>
<h1>从第 50 批到第 200 批，模型还会放大吗？</h1>
<p>同一题采样四次。如果四次都答错，F 组在训练时免收调用费。这里可以切换同一张图的答题方式，再看三个种子的整体表现。</p>
<section><h2>同一题，四种答法</h2><small>每个种子按固定规则取各类第一条。括号内是该类总数，类别可以重叠。切换策略观察选框位置与答案。</small>
<div><select id="pick" aria-label="案例"></select></div><p id="q"></p><div id="modes"></div>
<div class="row"><div class="preview"><div id="photo"><img id="full" alt="低清预览"><div id="rect"></div></div></div><div class="preview" id="crop"></div></div>
<p class="hint">橙框标出模型选的区域，局部图是工具实际返回的图片。强制画框时也由模型自己选位置。</p><p id="verdict"></p><details><summary>查看原始回答和视觉开销</summary><pre id="raw"></pre></details>
</section>
<section><h2>多放大与选对题，分别检验</h2><div id="splits"></div>
<p id="gain"></p><p id="choice"></p>
<p class="hint">先对同一张图的三个种子取平均，再按图抽样 3,000 次。括号内是 95% 区间，跨过零时，数据还不足以确定差异方向。</p>
<div id="scores" class="scroll"></div><p class="hint">A 不扣费，B 每次调用扣 0.10。F 只在同题四次全错时免扣。随机期望按每题 K/N 的触发概率计算，K 为实际完成的放大次数。K 为 0 或 N 时不能比较选题能力。</p></section>
<section><h2>验证集走势</h2><div class="row">CHARTS</div><small>验证集每次为同一批 150 题。没有标注调用或没有命中时，对应比率无分母，图中留空。</small></section>
<footer>非商业研究 · Mini-o3 / VisualProbe_train 与 YXNiu / Human-Search-Traces · 仅供本地学习</footer></main>
<script type="application/json" id="data">PAYLOAD</script><script>
const $=id=>document.getElementById(id), d=JSON.parse($("data").textContent);
const labels={recover:"放大救回",regress:"放大后转错",late:"续训后答对",miss:"框偏离",read_error:"命中读错",direct:"直答正确"};
const names={early:"50 批自主",late:"200 批自主",direct:"200 批禁用",forced:"200 批强制画框"};
let j=Math.max(0,d.examples.findIndex(c=>c.split==="fresh"&&c.category==="late"&&c.modes.late.call&&!c.modes.direct.correct)),branch="late";
const tag=s=>s==="fresh"?"新图":"内部测试";
function button(id,title,selected,fun){let b=document.createElement("button");b.textContent=title;b.className=selected?"active":"";b.onclick=fun;$(id).append(b)}
d.examples.forEach((c,i)=>$("pick").add(new Option(tag(c.split)+" · "+c.seed+" · "+labels[c.category]+"（"+c.n+"）",i)))
$("pick").value=String(j)
$("pick").onchange=e=>{j=Number(e.target.value);branch="late";show()}
function show(){
 const c=d.examples[j], t=c.task,r=c.modes[branch],call=r.call;
 $("q").textContent=t.question;$("full").src=d.assets[c.preview];$("crop").replaceChildren();$("modes").replaceChildren();
 for(const [k,v] of Object.entries(names))button("modes",v,k===branch,()=>{branch=k;show()});
 $("rect").hidden=!call;
 if(call){let [x,y,X,Y]=call.rect;Object.assign($("rect").style,{left:x*100/t.width+"%",top:y*100/t.height+"%",width:(X-x)*100/t.width+"%",height:(Y-y)*100/t.height+"%"});
 const img=new Image();img.src=d.assets[r.photo];img.alt="模型收到的局部图";$("crop").append(img)}else $("crop").textContent="未执行放大";
 $("verdict").textContent="模型回答 "+(r.pred??"未生成有效答案")+"　参考答案 "+t.answer+"　"+(r.correct?"答对":r.reason==="answer"?"答错":"无效 · "+r.reason)+(call&&call.coverage!=null?"　覆盖率 "+(100*call.coverage).toFixed(1)+"%":"");
 $("raw").textContent=t.sample_id+String.fromCharCode(10)+r.turns.map((a,i)=>"第 "+(i+1)+" 轮 · 处理视觉 token "+a.visual+" · 生成 "+a.generated+String.fromCharCode(10)+a.text).join(String.fromCharCode(10,10))
}
function table(split){
 $("splits").replaceChildren();for(const s of ["fresh","test"])button("splits",tag(s),s===split,()=>table(s));
 const change=(comparison,metric)=>{const v=d.intervals.find(t=>t.split===split&&t.comparison===comparison&&t.metric===metric);if(!v)return "无法比较";return (v.pp>0?"+":"")+v.pp.toFixed(2)+" 个百分点（"+v.lo.toFixed(2)+" 至 "+v.hi.toFixed(2)+"）"}
 $("gain").textContent="从 50 批到 200 批，自主正确率变化 "+change("F200 avg vs F50 avg","actual")+"，调用率变化 "+change("F200 avg vs F50 avg","call")+"。";
 $("choice").textContent="固定放大次数，再用同一套禁用和强制分支答题。第 200 批由模型选题相比随机选题，正确率差为 "+change("F200 vs random","chosen")+"。";
 const el=document.createElement("table");$("scores").replaceChildren();$("scores").append(el)
 const lines=[["模型","答对 / 题数","调用","无效","平均视觉 token","随机期望答对","相对随机百分点"]];
 d.results.filter(r=>r.split===split).forEach(r=>lines.push([r.model,r.ok+" / "+r.n,r.calls,r.invalid,r.visual.toFixed(1),r.expected_ok.toFixed(2),r.free_pp==null?"—":r.free_pp.toFixed(2)]))
 lines.forEach((row,i)=>{let tr=el.insertRow();for(let v of row){let td=document.createElement(i?"td":"th");td.textContent=v;tr.append(td)}})
}
show();table("fresh")
</script></html>"""
if __name__=="__main__":make()
