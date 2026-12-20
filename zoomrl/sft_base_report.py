"""Replay the saved decisions and compare by question, resampling whole charts."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import re
from decimal import Decimal
from .sft_baseline import tasks,prepare,load,setting,ROOT,OUT,file_sha,read,real,report
from .sft_union import union
from .chart_report import verify,detail
from .rl_metrics import csvout,pct

DEST=Path("reports/sft_base_dev")
ARMS=("preview","greedy","union","given2")
SCRIPTED={"preview":0,"greedy":0,"union":1,"given2":2}

def numeric_rescue(r,answer):
    """Secondary check for separator, integer trailing zeros or percent formatting only."""
    if r["reason"]!="bad_format":return False
    s=r["turns"][-1]["text"].strip()
    if not re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:[ ,][0-9]{3})+)(?:\.0+)?%?",s):return False
    return Decimal(s.removesuffix("%").replace(" ","").replace(",",""))==int(answer)

def checked():
    assert __debug__
    items=tasks()
    assert load(OUT/"protocol.json")["setting"]==setting()
    assert file_sha(ROOT/"evidence.jsonl")==load(ROOT/"manifest.json")["sha256"]["evidence"]
    ev={r["id"]:r for r in read(ROOT/"evidence.jsonl") if r["split"]=="dev"}
    assert len(ev)==len(items)
    docs={}
    for arm in ARMS:
        d=load(OUT/(arm+".json"))
        assert d["protocol"]==file_sha(OUT/"protocol.json") and d["arm"]==arm
        assert d["info"]==report(d["rows"])
        if arm=="union":assert d["code"]==file_sha(Path("zoomrl/sft_union.py"))
        assert [r["id"] for r in d["rows"]]==[t["sample_id"] for t in items if not SCRIPTED[arm] or len(t["refs"])==2]
        docs[arm]={r["id"]:r for r in d["rows"]}
    results=[]
    for t in items:
        k=t["sample_id"]
        q=ev[k]
        assert q["question"]==t["question"] and q["answer"]==t["answer"]
        assert q["boxes"]==t["refs"] and q["source"]==t["source"]
        assert (t["group"]=="count")==(q["op"]=="count")
        pair=prepare(t)
        entry=dict(q=q)
        for arm in ARMS:
            if k not in docs[arm]:continue
            r=docs[arm][k]
            verify(t,r,pair,True,"preview" if arm=="preview" else "greedy")
            assert all(turn.get("scripted",False)==(j<SCRIPTED[arm]) for j,turn in enumerate(r["turns"]))
            if arm=="union":
                assert r["calls"][0]["args"]["bbox_2d"]==union(q["boxes"]) and len(r["turns"])>=2
            if arm=="given2":
                assert [c["args"]["bbox_2d"] for c in r["calls"][:2]]==q["boxes"]
                assert len(r["turns"])>=3
            entry[arm]=r
        for im in pair:im.close()
        results.append(entry)
    return results

def cluster_pair(rows,new,old,nboot=5000):
    charts=defaultdict(list)
    delta=[]
    for e in rows:
        d=int(e[new]["correct"])-int(e[old]["correct"])
        charts[e["q"]["source"]].append(d)
        delta.append(d)
    c=[(sum(l),len(l)) for l in charts.values()]
    rng=Random(81928)
    sims=[]
    for _ in range(nboot):
        draw=rng.choices(c,k=len(c))
        x,n=map(sum,zip(*draw))
        sims.append(100*x/n)
    return dict(new=new,old=old,n=len(rows),charts=len(c),win=delta.count(1),loss=delta.count(-1),
                pp=round(100*sum(delta)/len(rows),3),lo=round(pct(sims,.025),3),hi=round(pct(sims,.975),3))

def hits(e):
    """A hit requires the entire annotated printed-number region in a single returned image."""
    targets=e["q"]["points"]
    covered=set()
    by_action=[]
    for c in e["greedy"]["calls"]:
        covered.update(i for i,p in enumerate(targets) if real.coverage(c["rect"],p["ink"])==1)
        by_action.append(len(covered))
    return by_action

def tabulate(entries):
    DEST.mkdir(exist_ok=True,parents=True)
    scores=[]
    effects=[]
    for tag,rows in [("all",entries)]+[("ref"+str(i),[e for e in entries if len(e["q"]["boxes"])==i]) for i in range(3)]+[
            (op,[e for e in entries if e["q"]["op"]==op]) for op in ("count","read","sum","difference")]+[
            ("ref2_"+op,[e for e in entries if len(e["q"]["boxes"])==2 and e["q"]["op"]==op]) for op in ("sum","difference")]:
        for arm in ARMS:
            if not all(arm in e for e in rows):continue
            rr=[e[arm] for e in rows]
            s=detail(rr)
            scores.append(dict(subset=tag,arm=arm,**s,
                model_visual=sum(t["visual"] for r in rr for t in r["turns"] if not t.get("scripted"))/len(rr),
                model_generated=sum(t["generated"] for r in rr for t in r["turns"] if not t.get("scripted"))/len(rr),
                scripted=SCRIPTED[arm]*len(rr),
                model_calls=s["total"]-SCRIPTED[arm]*len(rr),
                numeric_rescues=sum(numeric_rescue(e[arm],e["q"]["answer"]) for e in rows),
                bad_format=sum(r["reason"]=="bad_format" for r in rr),
                other_invalid=sum(r["reason"] not in ("bad_format","truncated","answer") for r in rr)))
        if tag in ("all","ref2"):
            for a,b in [("greedy","preview")]+([("given2","greedy"),("given2","preview"),
                    ("union","greedy"),("given2","union")] if tag=="ref2" else []):
                effects.append(dict(subset=tag,**cluster_pair(rows,a,b)))
    pairs=[]
    for e in entries:
        q=e["q"]
        ph=hits(e)
        p=dict(id=q["id"],source=q["source"],op=q["op"],ref_calls=len(q["boxes"]),
               answer=q["answer"],model_calls=len(ph),first_hits=ph[0] if ph else 0,
               all_hits=ph[-1] if ph else 0,targets=len(q["points"]))
        for arm in ARMS:
            if arm not in e:continue
            r=e[arm]
            p.update({arm+"_pred":r["pred"],arm+"_correct":int(r["correct"]),arm+"_reason":r["reason"]})
        pairs.append(p)
    coverage=[]
    grouped=defaultdict(list)
    for p in pairs:
        if p["ref_calls"]==2:grouped[p["model_calls"],p["all_hits"]].append(p)
    for (nc,nh),pp in sorted(grouped.items()):
        coverage.append(dict(calls=nc,targets_covered=nh,n=len(pp),
            additional_target_after_first=sum(p["all_hits"]>p["first_hits"] for p in pp),
            **{a+"_correct":sum(p[a+"_correct"] for p in pp) for a in ARMS}))
    for name,data in (("scores",scores),("effects",effects),("paired",pairs),("coverage",coverage)):
        csvout(DEST/(name+".csv"),data)
    for s in scores:
        print(s["subset"],s["arm"],s["ok"],s["n"],round(100*s["accuracy"],2),
              "invalid",s["invalid"],"called",s["calls"],"multi",s["multi"],"total",s["total"],
              "visual",round(s["visual"],1))
    for r in effects:print(r)
    for r in coverage:print(r)
    for arm in ARMS:
        print(arm,Counter(e[arm]["reason"] for e in entries if arm in e))

if __name__=="__main__":tabulate(checked())
