"""Replay the preparation run locally. No CUDA, network, policy update or held-out questions."""
from collections import Counter
from pathlib import Path
from html import escape
import argparse,math,re,tarfile
from .chart_grpo_data import verify as check_items,sources
from .chart_grpo import (spec,OUT,file_sha,load,groups,real,BA,SEEDS,report,
                         dataset,metrics,prepare,close,verify,ADAPTER)
from .chart_grpo_train import config,check_rows
from .chart_examples import image
from .rl_metrics import csvout

DEST=Path("reports/chart_grpo")

def unpack(path,digest):
    if not digest or file_sha(path)!=digest:raise ValueError("bad SHA-256")
    allowed=r"chart-grpo-(?:pilot|data|preflight)\.log|chart-grpo-v1/(?:pilot/(?:protocol|sample-\d{3})\.json|(?:greedy|preflight)\.json|(?:data|pilot|train)\.jsonl)"
    seen=set()
    with tarfile.open(path) as tar:
        for item in tar:
            if item.isdir() and item.name=="chart-grpo-v1/pilot":continue
            if not (item.isfile() and re.fullmatch(allowed,item.name) and not item.linkname and
                    item.name not in seen and 0<item.size<10_000_000):raise ValueError(item.name)
            seen.add(item.name)
            dest=Path("runs")/item.name
            if dest.exists():
                if dest.read_bytes()!=tar.extractfile(item).read():raise FileExistsError(dest)
            else:tar.extract(item,"runs",filter="data")

def audit():
    assert __debug__
    items=dataset("pilot")
    train=dataset("train")
    check_items(items+train,sources())
    lock=OUT/"pilot/protocol.json"
    assert load(lock)["spec"]==spec()
    pre=load(OUT/"preflight.json")
    assert pre["config"]==config() and pre["unchanged"] and pre["optimizer_steps"]==0
    assert pre["weights"]==ADAPTER and 0<pre["grad_norm"]<math.inf
    greedy=load(OUT/"greedy.json")
    assert greedy["adapter"]==ADAPTER and greedy["protocol"]==file_sha(lock)
    assert greedy["data"]==file_sha(OUT/"pilot.jsonl")
    assert len(greedy["rows"])==len(items) and greedy["info"]==report(greedy["rows"])
    records=[]
    for i in range(0,len(items),BA):
        doc=load(OUT/"pilot"/f"sample-{i//BA:03d}.json")
        chunk=items[i:i+BA]
        rr=doc["rows"]
        assert doc["key"]==file_sha(lock) and doc["seed"]==SEEDS["pilot"]+i//BA
        assert doc["summary"]==metrics(rr)
        if i//BA==pre["batch"]:
            assert pre["supervised_tokens"]==sum(r["length"] for r in rr if r["adv"])
            assert pre["active_trajectories"]==sum(bool(r["adv"]) for r in rr)
        imgs=[prepare(t) for t in chunk]
        check_rows(chunk,imgs,rr)
        for j,(t,pair,g) in enumerate(zip(chunk,imgs,groups(rr))):
            greedy_row=greedy["rows"][i+j]
            verify(t,greedy_row,pair,True,"greedy")
            assert abs(sum(r["adv"] for r in g))<1e-6
            records.append((t,g,greedy_row))
        close(imgs)
    return records

def coverage(t,r):
    return sum(any(real.coverage(c["rect"],p["ink"])==1 for c in r["calls"]) for p in t["points"])

def stats(records):
    table=[];paths=[]
    for key,rows in [("all",records)]+[(k,[v for v in records if k in (v[0]["kind"],v[0]["op"])])
               for k in ("near","far","sum","difference")]:
        draws=[r for _,g,_ in rows for r in g]
        m=metrics(draws)
        table.append(dict(subset=key,greedy_correct=sum(r["correct"] for _,_,r in rows),**m))
        print(key,m["questions"],"greedy",table[-1]["greedy_correct"],"draws",m["ok"],
              "all_correct",m["all_correct"],"mixed",m["mixed"],"all_wrong",m["all_wrong"],
              "active",m["active"],"counts",m["distinct_counts"])
    for t,g,_ in records:
        for r in g:
            paths.append(dict(id=t["sample_id"],draw=r["draw"],kind=t["kind"],op=t["op"],
                calls=len(r["calls"]),targets=coverage(t,r),pred=r["pred"],answer=t["answer"],
                correct=int(r["correct"]),reason=r["reason"],tokens=r["length"],reward=r["reward"],
                advantage=r["adv"],mixed=int(0<sum(z["correct"] for z in g)<len(g))))
    csvout(DEST/"summary.csv",table)
    csvout(DEST/"trajectories.csv",paths)
    print("groups by number of correct trajectories",Counter(sum(r["correct"] for r in g) for t,g,d in records))
    print("targets,correct",Counter((p["targets"],p["correct"]) for p in paths))
    print("calls",Counter(r["calls"] for r in paths))
    print("active draws",sum(p["advantage"]!=0 for p in paths))

def examples(records):
    sections=[]
    chosen=set()
    for label,predicate in (
            ("同一道题，有答对也有答错",lambda n,g:0<n<4 and len({len(r["calls"]) for r in g})>1),
            ("四次都答对",lambda n,g:n==4),
            ("四次都答错",lambda n,g:n==0 and all(r["reason"]=="answer" for r in g))):
        match=next(((t,g) for t,g,_ in records if predicate(sum(r["correct"] for r in g),g)
                    and t["sample_id"] not in chosen and all(p["label"].isdigit() for p in t["points"])),None)
        if match is None:continue
        t,g=match;chosen.add(t["sample_id"])
        full,view=prepare(t)
        sections.append(f'<article><h2>{label}</h2><small>{t["sample_id"]}</small><h3>{escape(t["question"])}</h3>'
            f'<p>标准答案 <b>{t["answer"]}</b>　组平均奖励 {g[0]["mean"]:.3f}　组内标准差 {g[0]["std"]:.3f}</p>')
        sections.append(image(view,"模型收到的预览图")+ '<div class="grid">')
        for r in g:
            color="#066451" if r["correct"] else "#a44319"
            pred=escape(r["pred"] or "无效输出")
            sections.append(f'<section><strong>轨迹 {r["draw"]+1}</strong><h3 style="color:{color}">回答 {pred}</h3>'
                f'<p>奖励 {r["reward"]:g}　优势 {r["adv"]:+.3f}</p><small>完整覆盖 {coverage(t,r)}/2 个目标数字</small>')
            for k,c in enumerate(r["calls"],1):
                sections.append(image(real.rgb(full,c["rect"]),f'第 {k} 次放大　{c["args"]["bbox_2d"]}'))
            sections.append("</section>")
        sections.append("</div></article>")
        full.close();view.close()
        print(label,t["sample_id"],t["answer"],[(r["pred"],round(r["adv"],3)) for r in g])
    page="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>GRPO 试采样 · 同题四条轨迹</title>
<style>body{font:16px/1.55 system-ui,sans-serif;background:#f5f5ef;color:#1b3636;margin:0}main{max-width:1240px;margin:auto;padding:22px}
article{border-top:2px solid #134945;margin:25px auto}section{background:white;border:1px solid #d5e1da;padding:14px;border-radius:15px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:12px}figure{margin:12px 0}
img{display:block;max-width:100%;object-fit:contain}section img{height:190px;margin:auto}
figcaption,small{font-size:13px;color:#506663}h3,p{margin:.55em 0}</style><main><small>QWEN3-VL-4B　/　SFT → GRPO</small>
<h1>同一道题的四次尝试</h1><p>工具放大框由模型独立采样。最终答案的奖励在同一道题内比较。优势为正时，更新会鼓励这条轨迹。优势为负时，更新会降低它的概率。整组同分时，该题没有更新信号。</p>
<p>这里展示的是更新前的真实试采样。标准答案和数字覆盖情况仅供核对。以下按条件选取年份或数值标签的例子。</p>"""
    (DEST/"pilot.html").write_text(page+"".join(sections)+"</main></html>",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--digest")
    a=parser.parse_args()
    if a.archive:unpack(a.archive,a.digest)
    records=audit()
    DEST.mkdir(exist_ok=True,parents=True)
    stats(records)
    examples(records)
    print("PILOT AUDIT OK")
