"""Self-contained examples selected from dev only. Replay verified model actions."""
from html import escape
from .sft_base_report import checked,DEST,hits,real,ARMS
from .sft_baseline import tasks,prepare
from .chart_examples import image

TITLE={"preview":"只看预览","greedy":"模型自己选框","union":"提供合并框","given2":"提供两个示范框"}
HEAD="""<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name="viewport" content="width=device-width,initial-scale=1"><title>同一道图表题，四种看法</title>
<style>
body{font:16px/1.58 system-ui,sans-serif;color:#1a393c;background:#f5f5ef;margin:0}
main{max-width:1210px;margin:auto;padding:24px 20px 72px}h1,h2,p{margin:.55em 0}
h1{font-size:clamp(25px,4vw,38px)}h2{font-size:23px}small,figcaption{color:#496360;font-size:14px}
nav{display:flex;gap:12px;flex-wrap:wrap}a{color:#006756}article{margin-top:25px;border-top:2px solid #1a393c;padding:16px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(265px,100%),1fr));gap:12px}
section,details{background:white;padding:14px;border:1px solid #d9dfd7;border-radius:12px}
figure{margin:12px 0}figcaption{font-size:13px;overflow-wrap:anywhere}img{display:block;margin:auto;max-width:100%}
section img{height:202px;object-fit:contain}b{display:block;margin:5px 0;font-size:19px;overflow-wrap:anywhere}
.ok{color:#087059}.bad{color:#ab4324}details{margin-top:10px}summary{cursor:pointer}
</style><main><small>QWEN3-VL-4B　/　基座模型　/　验证集</small><h1>同一道图表题，四种看法</h1>
<p>每组都从同一张预览图开始。前两组是模型独立作答，后两组由程序提供位置，模型自行读数并回答。工具实际返回的是下方图片。页面中的数字说明只供人工核对。</p>
<p>案例按指定条件挑选，用于查看成功与失败的具体过程。全体 607 道双次示范题的统计见报告。</p>"""

def render(entries):
    cases=[e for e in entries if "given2" in e]
    rules=[
        ("分两次放大后答对",lambda e:not e["preview"]["correct"] and not e["greedy"]["correct"] and not e["union"]["correct"] and e["given2"]["correct"]),
        ("合并框答对，两个框答错",lambda e:e["union"]["correct"] and not e["given2"]["correct"]),
        ("模型自己放大后答对",lambda e:not e["preview"]["correct"] and e["greedy"]["correct"] and e["greedy"]["calls"]),
        ("预览答对，自主放大后答错",lambda e:e["preview"]["correct"] and not e["greedy"]["correct"] and e["greedy"]["calls"]),
        ("模型主动连续放大",lambda e:len(e["greedy"]["calls"])>=2),
        ("四组都没答对",lambda e:not any(e[a]["correct"] for a in ARMS))]
    idx={t["sample_id"]:t for t in tasks()}
    used=set()
    parts=[];nav=[]
    for title,condition in rules:
        eligible=[e for e in cases if condition(e)]
        e=next((r for r in eligible if r["q"]["source"] not in used),None)
        if not e:continue
        q=e["q"]
        used.add(q["source"])
        full,view=prepare(idx[q["id"]])
        nav.append(f'<a href="#{q["id"]}">{title}</a>')
        values="　·　".join(escape(p["label"])+" → "+str(p["value"]) for p in q["points"])
        parts.append(f'<article id="{q["id"]}"><small>{q["id"]}　/　符合此条件的有 {len(eligible)} 题</small>'
                     f'<h2>{title}</h2><p>{escape(q["question"])}</p><p>{values}　　正确答案 <strong>{q["answer"]}</strong></p><div class="grid">')
        for a in ARMS:
            r=e[a]
            color,label=("ok","答对") if r["correct"] else ("bad","答错")
            pred=escape(r["pred"] if r["pred"] is not None else "无效输出 "+r["turns"][-1]["text"][:48])
            parts.append(f'<section><strong>{TITLE[a]}</strong><b class="{color}">{pred}　{label}</b>')
            if a=="preview":parts.append(image(view,"四组共用的初始预览图"))
            if a=="greedy":
                seq=hits(e)
                note="累计完整覆盖的目标数　"+" → ".join(map(str,seq)) if seq else "模型选择直接回答"
                parts.append(f"<small>{note}</small>")
            for j,c in enumerate(r["calls"],1):
                im=real.rgb(full,c["rect"])
                parts.append(image(im,f'第 {j} 次放大　{c["args"]["bbox_2d"]}'))
            parts.append("</section>")
        parts.append("</div><details><summary>展开原图核对数值</summary>"+image(full,"完整原图，仅供核对")+"</details></article>")
        print(q["id"],title,[e[a]["pred"] for a in ARMS],q["answer"])
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/"examples.html").write_text(HEAD+"<nav>"+"".join(nav)+"</nav>"+"".join(parts)+"</main></html>",encoding="utf-8")

if __name__=="__main__":render(checked())
