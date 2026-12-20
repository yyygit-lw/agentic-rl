"""Local, self-contained comparisons of the three checkpoints and their actual images."""
from html import escape
from .chart_examples import image
from .generalization_report import check, DEST, tabulate, g

HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>换一张图，还会放大吗？｜Qwen3-VL-4B</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18312e;background:#f4f5f2;font:16px/1.62 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:36px 20px 56px}h1,h2,h3,p{margin:.45em 0}h1{font-size:clamp(26px,4vw,42px)}
h2{font-size:24px;line-height:1.35}h3{font-size:18px}p{max-width:56em}small,figcaption{font-size:13px;color:#486660}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:22px 0}a{color:#096452;text-underline-offset:4px}
nav a{background:#fff;border:1px solid #c8d9d3;font-size:14px;padding:7px 12px;border-radius:8px;text-decoration:none}
nav a:hover,nav a:focus{border-color:#007968;background:#ebfff5}article{border-top:2px solid #244a44;margin:38px 0 0;padding:19px 0 5px}
.grid,.scores{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr))}
section,.box{background:#fff;border-radius:13px;padding:17px;border:1px solid #d5e1dd;min-width:0}
figure{margin:10px 0}img{max-width:100%;display:block;margin:0 auto}section img{height:180px;object-fit:contain}
summary{cursor:pointer}details{font-size:14px;margin:14px 0}figcaption{padding:5px}pre{overflow-wrap:anywhere;white-space:pre-wrap;color:#e3f4e9;background:#1e3934;padding:12px;border-radius:6px}
.ok{color:#006442}.miss{color:#9e411e}.question{font-size:19px;font-weight:500;overflow-wrap:anywhere}
b{font-variant-numeric:tabular-nums}table{border-collapse:collapse;font-size:14px;width:100%;margin:.9em 0}
td,th{font-variant-numeric:tabular-nums;text-align:right;padding:6px 0 6px 8px;border-bottom:1px solid #e6eae7}
th:first-child,td:first-child{text-align:left;padding-left:0}th{font-size:12px;color:#4b6862}
.bar{position:relative;padding:7px 4px}.bar span{position:relative;z-index:2}
.bar i{display:block;left:0;top:4px;bottom:4px;position:absolute;background:#d8f2e9;border-radius:3px}
.hint{background:#e7ede8;padding:10px 16px;border-radius:9px;margin:18px 0}.scoreline{font-size:15px}
@media print{article{break-before:page}nav{display:none}}
</style></head><body><main id="top">
<small>视觉 Agent 实验　/　Qwen3-VL-4B-Instruct　/　冻结末步权重</small>
<h1>换一张图，还会放大吗？</h1>
<p>三组题分别统计。新图沿用训练时的出题模板，ChartQA 原题保留数据集中的问法。所有模型从同一张缩略图开始，自主选择是否放大和放大哪里。下表给出自主调用成绩，展开可查看禁用工具的结果。</p>"""

LABELS = {"heldout":"同类新图", "fresh":"ChartQA 新题", "legacy":"历史复测"}
POLICIES = [("base","基座"),("sft","SFT"),("grpo","GRPO")]

def card(panel,scores,effects):
    stats = {r["policy"]:r for r in scores if r["panel"]==panel and r["subset"]=="all"}
    effect = next(r for r in effects if r["panel"]==panel and r["subset"]=="all" and
                  r["new"]=="grpo_greedy" and r["old"]=="sft_greedy")
    def table(mode):
        lines = ["<table><tr><th>模型</th><th>答对</th><th>正确率</th><th>放大次数</th></tr>"]
        for key,title in POLICIES:
            s = stats[key+"_"+mode]
            acc = 100*s["ok"]/s["n"]
            lines.append(f'<tr><td>{title}</td><td>{s["ok"]}</td><td class="bar"><i style="width:{acc}%"></i>'
                         f'<span>{acc:.2f}%</span></td><td>{s["total"]:,}</td></tr>')
        return "".join(lines)+"</table>"
    return (f'<div class="box"><small>{effect["charts"]} 张图　/　{effect["n"]} 题</small><h3>{LABELS[panel]}</h3>'
            +table("greedy")+f'<p class="scoreline">GRPO 相对 SFT <b>{effect["pp"]:+.2f}</b> 个百分点</p>'
            +f'<small>改对 {effect["win"]} 道，改错 {effect["loss"]} 道<br>配对 95% 区间 [{effect["lo"]:+.2f}, {effect["hi"]:+.2f}]</small>'
            +'<details><summary>禁用工具</summary>'+table("preview")+"</details></div>")

def examples(panels):
    used=set()
    def choose(panel,label,predicate):
        matches = [e for e in panels[panel] if predicate(e)]
        for e in matches:
            if e["q"]["source"] not in used:
                used.add(e["q"]["source"])
                yield label,e,len(matches)
                break
    def win(e,a,b):
        return e[a]["correct"] and not e[b]["correct"]
    def multi(e):
        return len(e["grpo_greedy"]["calls"])>=2
    model = "grpo_greedy"
    yield from choose("heldout","再放大后答对",lambda e:multi(e) and win(e,model,"grpo_once")
                      and e["grpo_once"]["reason"]=="answer" and not e["seen_text"])
    yield from choose("heldout","再放大后答错",lambda e:multi(e) and win(e,"grpo_once",model))
    yield from choose("heldout","SFT 答错，GRPO 答对",lambda e:win(e,model,"sft_greedy") and not e["seen_text"])
    yield from choose("heldout","SFT 答对，GRPO 答错",lambda e:win(e,"sft_greedy",model))
    yield from choose("fresh","基座答错，GRPO 答对",lambda e:win(e,model,"base_greedy") and e["task"]["origin"]==0)
    yield from choose("fresh","基座答对，GRPO 答错",lambda e:win(e,"base_greedy",model) and e["task"]["origin"]==0)
    yield from choose("fresh","题目要求单词，模型却给出数字",lambda e:e["task"]["group"]=="word" and
                      (e[model]["pred"] or "").isdecimal() and e["base_greedy"]["correct"])
    yield from choose("fresh","原题上 RL 改对",lambda e:win(e,model,"sft_greedy"))
    yield from choose("fresh","原题上 RL 改错",lambda e:win(e,"sft_greedy",model))
    yield from choose("fresh","原题上连续放大",multi)

def response(r):
    text = escape(r["pred"] if r["pred"] is not None else "无效输出")
    status,icon = ("ok","✓") if r["correct"] else ("miss","✗")
    return f'<b class="{status}">{icon} {text}</b>'

def entry(i,label,e,n):
    panel,q,t = e["panel"],e["q"],e["task"]
    full,view = g.prepare(panel,t)
    if panel=="heldout":
        note = "训练中出现过相同问句" if e["seen_text"] else "训练中未出现过相同问句"
        for p in q["points"]:
            note += f'　·　{escape(p["label"])} → {p["value"]}'
    else:
        note = "人工问题" if t["origin"]==0 else "机器生成的问题"
    parts = [f'<article id="case{i}"><small>{LABELS[panel]}　/　{q["id"]}　/　符合此筛选条件的共有 {n} 道</small>',
             f'<h2>{label}</h2><p class="question">{escape(q["question"])}</p>',
             f'<p>参考答案 <strong>{escape(q["answer"])}</strong>　<small>{note}</small></p>',
             image(view,"三组权重收到的初始预览"),'<div class="grid">']
    for key,name in POLICIES:
        r = e[key+"_greedy"]
        parts.append(f'<section><h3>{name}　{response(r)}</h3><small>自主放大 {len(r["calls"])} 次</small>')
        for j,c in enumerate(r["calls"],1):
            with g.real.rgb(full,c["rect"]) as tile:
                assert g.real.digest(tile.tobytes())==c["crop_sha256"]
                parts.append(image(tile,f'第 {j} 次　{c["args"]["bbox_2d"]}'))
        parts.append(f'<p>禁用工具　{response(e[key+"_preview"])}</p>')
        if key=="grpo":
            parts.append(f'<p>最多一次　{response(e["grpo_once"])}</p>')
        raw = "\n\n".join(escape(z["text"]) for z in r["turns"])
        parts.append('<details><summary>查看自主调用原文</summary><pre>'+raw+"</pre></details></section>")
    parts.append('</div><details><summary>展开原图核对</summary>'+image(full,"完整输入图片")+'</details><a href="#top">回到总表</a></article>')
    full.close()
    view.close()
    return "".join(parts)

def render(panels,scores,effects):
    cards = "".join(card(k,scores,effects) for k in g.SETS)
    sections,nav = [],[]
    for i,(label,e,n) in enumerate(examples(panels),1):
        nav.append(f'<a href="#case{i}">{i}　{LABELS[e["panel"]]} · {label}</a>')
        sections.append(entry(i,label,e,n))
        print(i,label,e["q"]["id"],e["q"]["question"],e["q"]["answer"],
              [e[k]["pred"] for k in ("base_greedy","sft_greedy","grpo_greedy","grpo_once")])
    page = (HEAD+'<div class="scores">'+cards+'</div><h2>逐题查看模型选的区域</h2>'
            '<p>每类按题序展示第一张尚未展示的图，类别可以重叠。第一例和第三例要求完整问句在训练中没有出现，第一例还要求限次时有有效回答。第五、六例限定人工问题，第七例要求基座答对。</p>'
            '<div class="hint">“最多一次”回放 GRPO 的首次决策和裁剪，再屏蔽工具调用起始标记。此限制导致部分无效回答。禁用工具会切换到直答提示。✓ 和 ✗ 表示与数据集短答案是否匹配。坐标以完整原图为准，范围 0–1000。</div>'
            '<nav>'+"".join(nav)+'</nav>'+"".join(sections)
            +'<footer>ChartQA　·　仅供本地学习　·　按图重抽 5,000 次计算配对区间</footer></main></body></html>')
    (DEST/"examples.html").write_text(page,encoding="utf-8")
    print("rendered",len(sections),page.count("<img "))

if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    panels = check()
    render(panels,*tabulate(panels))
