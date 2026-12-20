"""Offline paired examples selected by evaluation order. Use after the zero-fee audit."""
from html import escape
import csv
from .chart_zero_audit import DEST,evaluation,calls
from .chart_data import prepare,data,real
from .chart_examples import image
from .rl_metrics import csvout

def overlap():
    z=evaluation("zero","open")["rows"]
    records=[]
    for arm,mode in [("base","open"),("fee","open"),("zero","preview")]:
        other=evaluation(arm,mode)["rows"]
        assert len(z)==len(other)==240 and all(a["id"]==b["id"] for a,b in zip(z,other))
        for used,baseline in [(True,True),(True,False),(False,True),(False,False)]:
            pairs=[(a,b) for a,b in zip(z,other) if bool(calls(a))==used and bool(calls(b))==baseline]
            records.append(dict(reference=arm+"-"+mode,zero_called=int(used),reference_called=int(baseline),
                n=len(pairs),zero_ok=sum(a["correct"] for a,b in pairs),
                reference_ok=sum(b["correct"] for a,b in pairs),
                win=sum(a["correct"] and not b["correct"] for a,b in pairs),
                loss=sum(b["correct"] and not a["correct"] for a,b in pairs),
                same_crops=sum([c["rect"] for c in calls(a)]==[c["rect"] for c in calls(b)]
                               for a,b in pairs) if used and baseline else None))
    csvout(DEST/"overlap.csv",records)

def chart():
    with (DEST/"windows.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 300" font-size="14" fill="#1d3642" font-family="system-ui,sans-serif" role="img" aria-label="训练时每十批使用过工具的轨迹比例">',
         '<rect width="720" height="300" rx="12" fill="#f5f8f7"/>',
         '<text x="18" y="30" font-weight="700" font-size="17">训练时使用过放大的轨迹比例</text>']
    for i in range(5):
        y=244-i*46
        svg.append(f'<path d="M60 {y}H700" stroke="#d2dddf"/><text x="50" text-anchor="end" y="{y+4}">{25*i}%</text>')
        svg.append(f'<text x="{124+i*128}" y="272" text-anchor="middle">{i*10+1}–{i*10+10} 批</text>')
    for j,(arm,label,color) in enumerate([("fee","原扣费组","#586d96"),("zero","零费用组","#03765c")]):
        svg.append(f'<text x="{463+122*j}" y="30" fill="{color}">● {label}</text>')
        for i,r in enumerate(t for t in rows if t["arm"]==arm):
            v=float(r["call_rate"])
            x,y=124+i*128+46*(j-.5),244-v*184
            svg.append(f'<rect x="{x-19}" y="{y}" height="{244-y}" width="38" rx="2" fill="{color}"/>'
                       f'<text x="{x}" y="{y-6}" font-size="13" fill="{color}" text-anchor="middle">{v:.1%}</text>')
    svg.append('</svg>')
    return ''.join(svg)

def render():
    overlap()
    fig=chart()
    (DEST/"training.svg").write_text(fig)
    old=evaluation("fee","open")["rows"]
    new=evaluation("zero","open")["rows"]
    bare=evaluation("zero","preview")["rows"]
    tests=data()["test"]
    parts=["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChartQA · 取消放大费用</title>
<style>body{font:16px/1.6 system-ui,sans-serif;color:#18393e;max-width:970px;margin:auto;padding:24px;background:#eff4f2}h1,h2{line-height:1.3}h1{font-size:clamp(26px,5vw,39px)}h2{font-size:21px;margin-top:8px}article{background:white;padding:21px;border-radius:12px;margin:18px 0}svg{width:100%}figure{margin:0;min-width:0;background:#f5f8f8;padding:10px}img{display:block;margin:auto;max-width:100%}small,figcaption{font-size:14px;color:#48605e}.views{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:12px}pre{background:#153437;color:#fff;white-space:pre-wrap;overflow-wrap:anywhere;padding:14px}summary{cursor:pointer}b{color:#036451}</style>
<small>ChartQA　/　Qwen3-VL-4B-Instruct　/　50 批训练</small>
<h1>取消调用费用后，模型多看了哪些地方？</h1>
<p>两组都允许连续调用。每十批含 320 条随机轨迹。下面的案例按各类在测试集中首次出现的顺序选取，每类展示一条，类别可以重叠。</p>""",fig]
    counts=[]
    def text(r):
        return escape(str(r["pred"] if r["reason"]=="answer" else "无效输出"))+(" ✓" if r["correct"] else " ✗")
    def take(label,condition):
        picks=[i for i,triple in enumerate(zip(old,new,bare)) if condition(*triple)]
        counts.append((label,len(picks)))
        if not picks:return
        i=picks[0]
        a,b,p=old[i],new[i],bare[i]
        t=tests[i]
        assert t["sample_id"]==a["id"]==b["id"]==p["id"]
        full,view=prepare(t)
        panes=[image(view,"预览")]
        for j,c in enumerate(calls(b),1):
            tile=real.rgb(full,c["rect"])
            assert real.digest(tile.tobytes())==c["crop_sha256"]
            panes.append(image(tile,f'零费用组第 {j} 次放大 · {c["args"]["bbox_2d"]}'))
        turns=escape("\n\n".join(u["text"] for u in b["turns"]))
        parts.append(f"""<article><small>{t['sample_id']}　/　此类 {len(picks)} 题</small>
<h2>{label}</h2><p>{escape(t['question'])}</p><div class="views">{''.join(panes)}</div>
<p>参考答案 <b>{escape(t['answer'])}</b></p><p>原扣费组　{text(a)}<br>零费用组　{text(b)}<br>零费用组禁用工具　{text(p)}</p>
<details><summary>展开零费用组的生成记录</summary><pre>{turns}</pre></details></article>""")
    take("零费用组放大后答对，原组答错",lambda a,b,p:bool(calls(b)) and b["correct"] and not a["correct"])
    take("零费用组放大后答错，原组答对",lambda a,b,p:bool(calls(b)) and a["correct"] and not b["correct"])
    take("同一题连续放大",lambda a,b,p:len(calls(b))>1)
    take("同一权重允许放大时答对，禁用时答错",lambda a,b,p:bool(calls(b)) and b["correct"] and not p["correct"])
    take("同一权重允许放大时答错，禁用时答对",lambda a,b,p:bool(calls(b)) and not b["correct"] and p["correct"])
    take("没有调用也能答对",lambda a,b,p:not calls(b) and b["correct"])
    parts.append('<footer>测试集 240 张图。禁用工具时提示也会变化，个例不用于估算裁剪的独立效果。ChartQA · Masry 等 · HuggingFaceM4/ChartQA · 仅供本地学习</footer></html>')
    (DEST/"examples.html").write_text("".join(parts))
    print(counts)
if __name__=="__main__":render()
