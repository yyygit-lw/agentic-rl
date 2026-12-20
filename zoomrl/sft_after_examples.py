"""Side-by-side validation examples from actual base and SFT model output."""
from html import escape
from .sft_base_examples import HEAD
from .sft_results import coverage,audit,DEST,prepare,tasks,real
from .chart_examples import image

def render(rows):
    tasks_by_id={t["sample_id"]:t for t in tasks()}
    title="微调前后，模型把框画在哪里？"
    head=HEAD.split("<p>每组")[0].replace("同一道图表题，四种看法",title).replace("基座模型","LoRA SFT")
    head+="""<p>从 888 道验证题中按下列条件各挑选一例。每题先给两种模型相同的预览图与问题。
    两个模型分别决定是否放大、放大何处以及什么时候作答。这里并排显示模型真实选择的裁剪区域。
    没有给模型提供参考位置、下方的读数标注或答案。</p>
    <p>“覆盖”只表示目标数字完整落在返回的局部图内。即使框住两个数字，模型也可能读错、算错或返回无效格式。
    这些例子用于解释变化，请用报告里的全量数据比较准确率。</p>"""
    def pair(e):return len(e["q"]["boxes"])==2
    def fixed(e):return e["sft_greedy"]["correct"] and not e["base_greedy"]["correct"]
    def lost(e):return e["base_greedy"]["correct"] and not e["sft_greedy"]["correct"]
    def complete(e):
        s=coverage(e,"sft_greedy")
        return len(s)>1 and s[-1]==2 and s[0]<2
    rules=[
        ("第二处放大补齐数字，答案改对",lambda e:pair(e) and complete(e) and fixed(e)),
        ("放大一次后答对数值差",lambda e:pair(e) and e["q"]["op"]=="difference" and
            not e["q"]["points"][0]["percent"] and fixed(e) and len(e["sft_greedy"]["calls"])==1),
        ("增加放大后反而答错",lambda e:lost(e) and len(e["sft_greedy"]["calls"])>len(e["base_greedy"]["calls"])),
        ("两个数字都入框，仍然答错",lambda e:pair(e) and complete(e) and not e["sft_greedy"]["correct"]),
        ("多次放大仍缺少数字",lambda e:pair(e) and len(e["sft_greedy"]["calls"])>1 and coverage(e,"sft_greedy")[-1]<2),
        ("微调后主动选择直接回答",lambda e:not e["sft_greedy"]["calls"] and e["sft_greedy"]["correct"])]
    seen=set()
    body=[];nav=[]
    for label,cond in rules:
        eligible=[e for e in rows if cond(e)]
        e=next((e for e in eligible if e["q"]["source"] not in seen),None)
        if e is None:continue
        q=e["q"];k=q["id"];seen.add(q["source"])
        full,view=prepare(tasks_by_id[k])
        nav.append(f'<a href="#{k}">{label}</a>')
        note="　·　".join(escape(p["label"])+" → "+str(p["value"]) for p in q["points"])
        body.append(f'<article id="{k}"><small>{k}　/　满足这一条件的有 {len(eligible)} 题</small><h2>{label}</h2>'
                    f'<p>{escape(q["question"])}</p><p>{note}　　正确答案 <strong>{q["answer"]}</strong></p>'
                    '<div class="grid"><section><strong>初始预览</strong>'+image(view,"模型使用的初始图像"))
        for prefix,name in (("base","基座"),("sft","微调后")):
            r=e[prefix+"_preview"]
            s=r["pred"] if r["pred"] is not None else "无效"
            body.append(f'<p>{name}禁用工具时回答 {escape(s)}</p>')
        body.append("</section>")
        for model,name in (("base_greedy","基座自主作答"),("sft_greedy","微调后自主作答")):
            r=e[model]
            color,judgement=("ok","答对") if r["correct"] else ("bad","答错")
            pred=escape(r["pred"] if r["pred"] is not None else "无效输出 "+r["turns"][-1]["text"][:44])
            body.append(f'<section><strong>{name}</strong><b class="{color}">{pred}　{judgement}</b>')
            if not r["calls"]:body.append("<small>直接回答</small>")
            for j,(c,num) in enumerate(zip(r["calls"],coverage(e,model)),1):
                im=real.rgb(full,c["rect"])
                assert real.digest(im.tobytes())==c["crop_sha256"]
                label=f'第 {j} 次放大　{c["args"]["bbox_2d"]}'
                if q["points"]:label+=f'　累计覆盖 {num}/{len(q["points"])} 个数字'
                body.append(image(im,label))
                im.close()
            body.append("</section>")
        body.append("</div><details><summary>展开原图核对</summary>"+image(full,"原图")+"</details></article>")
        full.close();view.close()
        print(k,q["question"],q["answer"],e["base_greedy"]["pred"],e["sft_greedy"]["pred"])
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/"examples.html").write_text(head+"<nav>"+"".join(nav)+"</nav>"+"".join(body)+"</main></html>",encoding="utf-8")

if __name__=="__main__":render(audit()[0])
