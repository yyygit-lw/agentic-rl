"""A small offline atlas from the verified ChartQA rollouts."""
from html import escape
from io import BytesIO
import base64
from .chart_report import R,calls,OUT,data,load,real,prepare

def image(im,caption):
    raw=BytesIO()
    im.save(raw,format="PNG")
    enc=base64.b64encode(raw.getvalue()).decode("ascii")
    return f'<figure><img alt="{escape(caption)}" src="data:image/png;base64,{enc}"><figcaption>{escape(caption)}</figcaption></figure>'

def render():
    splits=data()
    def pred(label):return load(OUT/"eval"/(label+".json"))["rows"]
    b=pred("base-open-test-greedy")
    a=pred("one-open-test-greedy")
    z=pred("open-open-test-greedy")
    prior=pred("open-one-test-greedy")
    direct=pred("open-open-test-preview")
    baseline=pred("base-one-test-preview"),pred("base-one-test-greedy"),b
    single=pred("one-one-test-preview"),pred("one-one-test-greedy"),a
    policies={"原始基座":baseline,"单次调用训练":single,"多次调用训练":(direct,prior,z)}
    selected=[]
    def take(title,source,rows,condition):
        candidates=[(i,r) for i,r in enumerate(rows) if condition(i,r)]
        if candidates:
            i,r=candidates[0]
            selected.append((title,source,splits["test"][i],r,len(candidates),i))
    take("允许再看后答对","多次调用训练",z,lambda i,r:len(calls(r))>1 and r["correct"] and not prior[i]["correct"])
    take("放大多次仍答错","多次调用训练",z,lambda i,r:len(calls(r))>1 and not r["correct"])
    take("基座连续放大","原始基座",b,lambda i,r:len(calls(r))>1)
    take("单次训练后放开次数","单次调用训练",a,lambda i,r:len(calls(r))>1)
    for source,policy in [("原始基座",baseline),("单次调用训练",single)]:
        take(source+" · 调用后答对",source,policy[2],lambda i,r:calls(r) and r["correct"] and not policy[0][i]["correct"])
        take(source+" · 调用后答错",source,policy[2],lambda i,r:calls(r) and not r["correct"] and policy[0][i]["correct"])
    take("可调用时答对","多次调用训练",z,lambda i,r:calls(r) and r["correct"] and not direct[i]["correct"])
    take("禁用工具时答对","多次调用训练",z,lambda i,r:calls(r) and not r["correct"] and direct[i]["correct"])
    take("直接答对","多次调用训练",z,lambda i,r:not calls(r) and r["correct"])
    train=[r for n in range(1,51) for r in load(OUT/"open"/f"batch-{n:03d}.json")["rows"]]
    probe=pred("base-open-train-box")
    choices=[(i,r) for i,r in enumerate(probe) if len(calls(r))>=2]
    if choices:
        i,r=choices[0]
        selected.append(("基座随机采样 · 连续放大","原始基座",splits["train"][i//4],r,len(choices),None))
    for answer in (True,False):
        cases=[(i,r) for i,r in enumerate(train) if len(calls(r))>=2 and r["correct"]==answer]
        if cases:
            i,r=cases[0]
            selected.append(("训练采样 · 连续放大后"+("答对" if answer else "未答对"),"多次调用训练",splits["train"][i//4],r,len(cases),None))
    header="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChartQA · 模型看了哪几处</title><style>
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;background:#f0f4f3;color:#16363c;margin:0 auto;padding:24px 16px;max-width:1080px}
h1,h2{line-height:1.25}h1{font-size:clamp(26px,4vw,38px)}h2{margin:6px 0;font-size:22px}a{display:inline-block;color:#14675c;margin-right:12px}small,figcaption{color:#39605b}
article{background:white;border:1px solid #d3e0db;border-radius:14px;margin:18px 0;padding:19px}figure{margin:0;background:#f3f6f5;padding:10px;border-radius:10px;min-width:0}
.grid{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}img{display:block;max-width:100%;margin:0 auto 8px}figcaption{font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#122d33;color:white;border-radius:8px;padding:13px}
b{color:#125950}summary{cursor:pointer}.q{font-size:18px}nav{line-height:2}</style>
<header id="top"><small>Qwen3-VL-4B-Instruct　/　ChartQA　/　工具调用记录</small><h1>模型放大了哪几处？</h1>
<p>从左到右依次为预览和实际返回的局部图。坐标对应完整图像，范围 0–1000。每类展示按固定顺序遇到的第一条，类别可重叠。训练采样与测试结果分开标记。</p></header>"""
    nav=[]
    sections=[]
    def answer_text(r):return escape(str(r["pred"] if r["pred"] is not None else "无效输出（"+r["reason"]+"）"))
    for k,(label,source,t,r,n,i) in enumerate(selected):
        assert r["id"]==t["sample_id"]
        nav.append(f'<a href="#ex{k}">{label}</a>')
        full,view=prepare(t)
        imgs=[image(view,"初始预览")]
        for j,c in enumerate(calls(r),1):
            tile=real.rgb(full,c["rect"])
            assert real.digest(tile.tobytes())==c["crop_sha256"]
            imgs.append(image(tile,f'第 {j} 次放大 · {c["args"]["bbox_2d"]}'))
        raw=escape("\n\n".join(f'第 {j} 轮 · 生成 {turn["generated"]} 个 token\n{turn["text"]}' for j,turn in enumerate(r["turns"],1)))
        comparison=""
        if i is not None:
            answers=" ｜ ".join(answer_text(v[i]) for v in policies[source])
            comparison=f"<p>上方显示允许多次调用时的真实过程。相同权重在禁用工具、允许一次、允许多次时分别回答 <b>{answers}</b></p>"
        elif "reward" in r:comparison=f'<p>该条训练轨迹的奖励为 {r["reward"]:.2f}，组内优势为 {r["adv"]:.3f}。</p>'
        else:comparison='<p>基座在训练题上随机采样，未用此轨迹更新模型。</p>'
        sections.append(f"""<article id="ex{k}"><small>{'测试题' if i is not None else '训练轨迹'}　/　{source}　/　{t['sample_id']}　/　同类共 {n} 条</small>
<h2>{label}</h2><p class="q">{escape(t["question"])}</p><div class="grid">{''.join(imgs)}</div>
<p><b>参考答案 {escape(t["answer"])}　模型回答 {answer_text(r)}　{'✓ 答对' if r['correct'] else '未答对'}</b></p>
{comparison}<details><summary>查看模型原始输出</summary><pre>{raw}</pre></details><a href="#top">返回目录</a></article>""")
    assert sections
    page=header+"<nav>"+"".join(nav)+"</nav>"+"".join(sections)+"<footer>ChartQA · Masry 等 · HuggingFaceM4/ChartQA · 仅供本地学习</footer></html>"
    (R/"examples.html").write_text(page)
    print(len(sections),"examples",page.count("<img "), "images")
if __name__=="__main__":render()
