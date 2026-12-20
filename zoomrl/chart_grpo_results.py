"""Recheck the final GRPO dev comparisons and render actual crops offline."""
from pathlib import Path
from collections import Counter
from html import escape
import statistics
from .chart_grpo_full import (BASE,POLICY,END,ADAPTER,dev_tasks,verify,real,core,plan,
    file_sha,load,prepare,close,report)
from .sft_io import ROOT,read
from .sft_base_report import cluster_pair,hits
from .chart_examples import image
from .rl_metrics import csvout

DEST=Path("reports/chart_grpo")
MODES=("preview","greedy")
NAMES=("sft","grpo")

def checked():
    protocol=POLICY/"protocol.json"
    assert load(protocol)["config"]==plan()
    last=load(POLICY/"last.json")
    assert last["step"]==END and file_sha(POLICY/last["optimizer"])==last["opt_hash"]
    folder=core.restore(last,file_sha(protocol))
    server=load(POLICY/"results.json")
    audit=load(POLICY/"audit.json")
    assert server["adapter"]==audit["adapter"]==last["hash"]
    assert file_sha(ROOT/"evidence.jsonl")==load(ROOT/"manifest.json")["sha256"]["evidence"]
    ev={q["id"]:q for q in read(ROOT/"evidence.jsonl") if q["split"]=="dev"}
    tasks=dev_tasks()
    assert len(tasks)==len(ev)==888
    arms={}
    for mode in MODES:
        old=load(BASE.parent/"eval"/(mode+".json"))
        new=load(folder/(mode+".json"))
        assert old["key"]["adapter"]==ADAPTER and new["adapter"]==last["hash"]
        for name,d in zip(NAMES,[old,new]):
            rr=d["rows"]
            assert len(rr)==len(tasks)
            assert report(rr)==server["scores"][mode][name]
            arms[name+"_"+mode]=rr
    results=[]
    for i,t in enumerate(tasks):
        pair=prepare(t)
        q=ev[t["sample_id"]]
        assert q["answer"]==t["answer"] and q["question"]==t["question"] and q["boxes"]==t["refs"]
        entry={"q":q,"task":t}
        for k,rows in arms.items():
            r=rows[i]
            assert not any(turn.get("scripted") for turn in r["turns"])
            verify(t,r,pair,True,k.split("_")[1])
            entry[k]=r
        close([pair])
        results.append(entry)
    for mode in MODES:
        paired=[dict(q=e["q"],sft=e["sft_"+mode],grpo=e["grpo_"+mode]) for e in results]
        assert cluster_pair(paired,"grpo","sft")==server["scores"][mode]["paired"]
    csvout(DEST/"effects.csv",[dict(mode=mode,**server["scores"][mode]["paired"]) for mode in MODES])
    return results,audit

def calls(e):
    return tuple(len(e[name+"_greedy"]["calls"]) for name in NAMES)

def paired(group,mode):
    a,b=([e[k+"_"+mode] for e in group] for k in NAMES)
    wins=sum(not x["correct"] and y["correct"] for x,y in zip(a,b))
    losses=sum(x["correct"] and not y["correct"] for x,y in zip(a,b))
    return dict(n=len(group),sft_ok=sum(x["correct"] for x in a),grpo_ok=sum(y["correct"] for y in b),
        win=wins,loss=losses,net=wins-losses,pp=round(100*(wins-losses)/len(group),3),
        sft_calls=sum(len(x["calls"]) for x in a),grpo_calls=sum(len(y["calls"]) for y in b))

def coverage(e,name):
    return hits(dict(q=e["q"],greedy=e[name+"_greedy"]))

def tables(rows,audit):
    subsets={"all":rows}
    for i in range(3):subsets["ref"+str(i)]=[e for e in rows if len(e["q"]["boxes"])==i]
    for op in ("sum","difference","count","read"):subsets[op]=[e for e in rows if e["q"]["op"]==op]
    for pair in sorted({calls(e) for e in rows}):
        subsets["calls_%d_to_%d"%pair]=[e for e in rows if calls(e)==pair]
    scores=[]
    for label,group in subsets.items():
        for mode in MODES:
            if label.startswith("calls_") and mode!="greedy":continue
            scores.append(dict(subset=label,mode=mode,**paired(group,mode)))
    csvout(DEST/"comparisons.csv",scores)
    details=[]
    for e in rows:
        q=e["q"];d=dict(id=q["id"],source=q["source"],op=q["op"],reference_calls=len(q["boxes"]),answer=q["answer"])
        for name in NAMES:
            r=e[name+"_greedy"]
            h=coverage(e,name)
            d.update({name+"_prediction":r["pred"],name+"_correct":int(r["correct"]),
                      name+"_calls":len(h),name+"_targets":(h or [0])[-1],name+"_reason":r["reason"]})
        details.append(d)
    csvout(DEST/"paired.csv",details)
    for label in ["ref2","calls_1_to_2"]:
        for name in NAMES:
            print(label,name,Counter((coverage(e,name) or [0])[-1] for e in subsets[label]))
    stats=audit["stats"]
    assert len(stats)==END and audit["updates"]==sum(x["updated"] for x in stats)
    train=[]
    for i in range(0,len(stats),50):
        block=stats[i:i+50]
        train.append(dict(first=i+1,last=i+len(block),updates=sum(x["updated"] for x in block),
            correct=sum(x["ok"] for x in block),draws=sum(x["n"] for x in block),
            mean_calls=statistics.mean(x["mean_calls"] for x in block),
            active=sum(x["active"] for x in block),mixed=sum(x["mixed"] for x in block),
            fee_only=sum(x["fee_only"] for x in block),seconds=sum(x["seconds"] for x in block)))
    csvout(DEST/"training.csv",train)
    print("first and last windows",train[0],train[-1])

def examples(rows):
    styles="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>GRPO 之前和之后</title><style>
    body{font:16px/1.6 system-ui,sans-serif;color:#143937;background:#f6f6f2;margin:0}
    main{max-width:1180px;margin:auto;padding:24px 20px 60px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(290px,100%),1fr));gap:16px}
    section{border-radius:12px;background:white;border:1px solid #d2deda;padding:16px}
    article{border-top:2px solid #234c44;margin-top:32px;padding-top:15px}h1,h2,p{margin:.48em 0}
    figure{margin:12px 0}img{display:block;margin:auto;max-width:100%}section img{object-fit:contain;height:210px}
    figcaption,small{font-size:13px;color:#536767}summary{cursor:pointer}details{padding:12px 0}
    </style><main><small>QWEN3-VL-4B　/　验证集　/　自主调用</small><h1>多看一次，哪些答案变了？</h1>
    <p>888 题里有 82 题从放大一次改为两次。其中 24 道由错变对，4 道由对变错，54 道对错不变。以下按结果挑选样例，两次运行的首次选框也可能不同。</p>
    <p>每题从相同的预览图开始，后续图片由模型自主调用 zoom 获得。标准数值和覆盖统计只用于核对。</p>"""
    sections=[]
    used=set()
    for pair,old,new,title in [((1,2),False,True,"增加一次放大后答对"),((1,2),True,False,"增加一次放大后答错"),
                               ((1,2),True,True,"两次都答对，GRPO 多调用一次"),((2,2),False,True,"调用次数相同，答案改对"),
                               ((2,2),True,False,"调用次数相同，答案改错")]:
        options=[e for e in rows if calls(e)==pair and e["sft_greedy"]["correct"]==old and e["grpo_greedy"]["correct"]==new]
        options.sort(key=lambda e:(not all(p["label"].isdigit() for p in e["q"]["points"]),e["q"]["id"]))
        e=next((x for x in options if x["q"]["source"] not in used),None)
        if not e:continue
        q=e["q"];used.add(q["source"])
        full,view=prepare(e["task"])
        note="　·　".join(escape(p["label"])+" → "+str(p["value"]) for p in q["points"])
        sections.append(f'<article><small>{q["id"]}　/　该类共 {len(options)} 题</small><h2>{title}</h2>'
                        f'<p>{escape(q["question"])}</p><p>{note}　　正确答案 <strong>{q["answer"]}</strong></p>'
                        '<div class="grid"><section><b>初始预览</b>'+image(view,"两个模型收到的相同预览图")+'</section>')
        for name in NAMES:
            r=e[name+"_greedy"]
            answer=escape(r["pred"] or "无效回答")
            color="#116350" if r["correct"] else "#a73719"
            sections.append(f'<section><b>{name.upper()}　放大 {len(r["calls"])} 次</b><h3 style="color:{color}">回答 {answer}</h3>')
            for j,(c,nhit) in enumerate(zip(r["calls"],coverage(e,name)),1):
                tile=real.rgb(full,c["rect"])
                assert real.digest(tile.tobytes())==c["crop_sha256"]
                sections.append(image(tile,f"第 {j} 次放大　累计覆盖 {nhit}/2 个数字"))
                tile.close()
            sections.append("</section>")
        sections.append("</div><details><summary>展开原图核对</summary>"+image(full,"原图")+"</details></article>")
        close([(full,view)])
        print(q["id"],q["question"],q["answer"],e["sft_greedy"]["pred"],e["grpo_greedy"]["pred"])
    (DEST/"examples.html").write_text(styles+"".join(sections)+"</main></html>",encoding="utf-8")

if __name__=="__main__":
    assert __debug__
    DEST.mkdir(exist_ok=True,parents=True)
    rows,audit=checked()
    tables(rows,audit)
    examples(rows)
    print("DEV VERIFIED",len(rows))
