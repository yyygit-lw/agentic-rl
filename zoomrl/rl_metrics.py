"""Paired inference. Scene, not trajectory, is the sampling unit. Stdlib only."""
import argparse,csv,math,random,statistics as st,json
from pathlib import Path
from collections import Counter,defaultdict
from .rl_eval import DEST,MODES,BASE,file_for,subsets,get,plan,match
from .vp_full import visual_tokens,canonical,act,real,LIMIT,read,ROOT
from .rl_core import fingerprint,replace,summary

def pct(xs,q):
    x=sorted(xs)
    i=q*(len(x)-1)
    return x[int(i)]+(i-int(i))*(x[math.ceil(i)]-x[int(i)])

def csvout(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def audit(t,r):
    assert r["id"]==t["sample_id"] and r["group"]==t["group"]
    mode=r["mode"]
    turns=r["turns"]
    c=r["call"]
    assert 0<sum(z["generated"] for z in turns)<=LIMIT and all(z["generated"]==len(z["token_ids"]) for z in turns)
    assert len(turns)==1+int(c is not None and mode in ("free","forced") and turns[0]["generated"]<LIMIT)
    assert bool(c) or mode not in ("oracle","wrong","forced")
    if c:
        assert mode not in ("preview","high")
        assert c["rect"]==real.rectangle("box",c["args"],t["width"],t["height"])
        if mode in ("free","forced"):
            assert act(turns[0],True)==("zoom",c["args"])
        else:
            assert c["args"]==real.reference(t,"box_ref" if mode=="oracle" else "wrong_box")
        cov=real.coverage(c["rect"],t["bbox"]) if t["bbox"] else None
        assert cov==c["coverage"]
    first=visual_tokens(*r["preview_size"])
    for j,z in enumerate(turns):
        assert z["visual"]==first+(visual_tokens(*c["size"]) if j or mode in ("oracle","wrong") else 0)
    reason,pred=act(turns[-1],mode=="free" and len(turns)==1)
    if reason=="zoom": reason,pred=("truncated" if c else "invalid_coordinates"),None
    assert (reason,pred)==(r["reason"],r["pred"])
    assert r["correct"]==(canonical(pred,t["group"])==canonical(t["answer"],t["group"]))
    assert math.isfinite(r["ms"]) and r["ms"]>0

def stats(rows,timed=True):
    info=summary(rows)
    n=len(rows)
    seen=[r for r in rows if r["call"] and r["call"]["coverage"] is not None]
    hit=[r for r in seen if r["call"]["coverage"]>=.5]
    vnew=st.mean(max(t["visual"] for t in r["turns"]) for r in rows)
    return dict(**info,accuracy=info["ok"]/n,call_rate=info["calls"]/n,invalid_rate=info["invalid"]/n,
        trunc_rate=info["trunc"]/n,unique_visual=vnew,repeated_visual=info["visual"]-vnew,
        measured_calls=len(seen),hits=len(hit),hit_rate=len(hit)/len(seen) if seen else None,
        read_rate=sum(r["correct"] for r in hit)/len(hit) if hit else None,
        p50_ms=pct([r["ms"] for r in rows],.5) if timed else None,
        p95_ms=pct([r["ms"] for r in rows],.95) if timed else None)

def paired(new,old,nboot=3000):
    assert len(new)==len(old) and new
    delta=[float(a)-float(b) for a,b in zip(new,old)]
    rng=random.Random(524203)
    dist=[100*sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(nboot)]
    return dict(n=len(new),win=sum(x==1 for x in delta),loss=sum(x==-1 for x in delta),
                pp=100*st.mean(delta),lo=pct(dist,.025),hi=pct(dist,.975))

def randomize(free,forced,direct,nseed=1000):
    n=len(free)
    assert n==len(forced)==len(direct)
    assert all(a["id"]==b["id"]==c["id"] and b["call"] and not c["call"] for a,b,c in zip(free,forced,direct))
    k=sum(bool(r["call"]) for r in free)
    mean_probs=[(k*b["correct"]+(n-k)*c["correct"])/n for b,c in zip(forced,direct)]
    dif=paired([r["correct"] for r in free],mean_probs)
    dif.pop("win")
    dif.pop("loss")
    draws=[]
    for seed in range(nseed):
        idx=set(random.Random(1729000+seed).sample(range(n),k))
        r=stats([forced[i] if i in idx else direct[i] for i in range(n)],False)
        assert r["calls"]==k
        draws.append(dict(seed=1729000+seed,**r))
    avg={key:st.mean(r[key] for r in draws if r[key] is not None) if any(r[key] is not None for r in draws) else None
            for key in draws[0] if key!="seed"}
    spread={key:st.stdev(r[key] for r in draws) for key in ("accuracy","visual","ok","unique_visual","generated")}
    return dict(expected=st.mean(mean_probs),delta=dif,sd=spread,mean=avg,degenerate=k in (0,n)),draws

def collect():
    locked=get(DEST/"freeze.json")
    assert locked["spec"]==plan()
    digest=fingerprint(DEST/"freeze.json")
    data=subsets()
    groups={}
    for split,tasks in data.items():
        for arm,modes in MODES.items():
            for mode in modes if split=="test" else ["free"]:
                item=get(file_for(arm,split,mode))
                assert item["lock"]==digest
                rows=item["rows"]
                selected=[t for t in tasks if t["bbox"] or mode not in ("wrong","oracle")]
                assert len(selected)==len(rows)
                for t,r in zip(selected,rows):
                    assert (r["model"],r["mode"],r["split"])==(arm,mode,split)
                    audit(t,r)
                groups[split,arm+"."+mode]=rows
    assert get(file_for("B","test","high"))["info"]["side"]==match(data["test"],groups["test","B.free"])
    return groups,data

def cases(groups):
    direct=groups["test","B.preview"]
    free=groups["test","B.free"]
    oracle={r["id"]:r for r in groups["test","B.oracle"]}
    wrong={r["id"]:r for r in groups["test","B.wrong"]}
    examples={k:[] for k in ("direct","rescue","regress","zoom_error","miss","hit_error","oracle_gain","invalid")}
    for a,d in zip(free,direct):
        c=a["call"]
        i=a["id"]
        if not c and a["correct"]: examples["direct"].append(i)
        if c and a["correct"] and not d["correct"]: examples["rescue"].append(i)
        if c and not a["correct"] and d["correct"]: examples["regress"].append(i)
        if c and not a["correct"]: examples["zoom_error"].append(i)
        if c and c["coverage"] is not None:
            if c["coverage"]<.5: examples["miss"].append(i)
            elif not a["correct"]: examples["hit_error"].append(i)
        if i in oracle and oracle[i]["correct"] and not wrong[i]["correct"]: examples["oracle_gain"].append(i)
        if a["reason"]!="answer": examples["invalid"].append(i)
    return examples

def compute(out):
    out.mkdir(exist_ok=True,parents=True)
    groups,data=collect()
    tasks={t["sample_id"]:t for rows in data.values() for t in rows}
    table=[]
    breakdown=[]
    pairs=[]
    errors=[]
    for (split,mode),rows in groups.items():
        table.append(dict(split=split,condition=mode,**stats(rows)))
        sub=defaultdict(list)
        for r in rows:
            t=tasks[r["id"]]
            sub["difficulty",t["source_difficulty"] or "unlabeled"].append(r)
            sub["category",t["group"]].append(r)
            if not r["correct"]:
                errors.append(dict(split=split,condition=mode,id=r["id"],group=t["group"],
                      reason=r["reason"],answer=t["answer"],prediction=r["pred"],
                      called=bool(r["call"]),coverage=(r["call"] or {}).get("coverage")))
        for (dimension,label),items in sub.items():
            breakdown.append(dict(split=split,condition=mode,by=dimension,label=label,**stats(items)))
    csvout(out/"errors.csv",errors)
    csvout(out/"subgroups.csv",breakdown)
    for split in data:
        tests=[("B.free","base.free"),("A.free","base.free"),("B.free","A.free")]
        if split=="test":
            tests.extend([("B.free","B.preview"),("B.free","B.forced"),("B.free","B.high"),
                          ("B.oracle","B.wrong"),("B.oracle","B.preview"),("B.oracle","B.free"),
                          ("B.free","base.preview"),("base.free","base.preview")])
        for new,old in tests:
            d1={r["id"]:r for r in groups[split,new]}
            d2={r["id"]:r for r in groups[split,old]}
            ids=sorted(d1.keys()&d2.keys())
            for metric in ("correct","call"):
                pairs.append(dict(split=split,new=new,old=old,metric=metric,
                    **paired([bool(d1[i][metric]) for i in ids],[bool(d2[i][metric]) for i in ids])))
    rnd,draws=randomize(*(groups["test","B."+key] for key in ["free","forced","preview"]))
    table.append(dict(split="test",condition="B.random",**rnd["mean"]))
    pairs.append(dict(split="test",new="B.free",old="B.random",metric="correct",**rnd["delta"]))
    csvout(out/"random.csv",draws)
    csvout(out/"paired.csv",pairs)
    csvout(out/"results.csv",table)
    replace(out/"metrics.json",dict(table=table,pairs=pairs,random=rnd,cases=cases(groups)))
    intervals=[]
    dev=[]
    trainings={}
    for name in ["pilot","A","B"]:
        from .rl_gate import verify
        steps,state=verify(name)
        intervals.extend(dict(run=name,**s) for s in steps)
        for step in range(25,len(steps)+1,25):
            dev.append(dict(run=name,**get(BASE/name/f"dev-{step:03d}.json")["info"]))
        trainings[name]=dict(steps=len(steps),nonempty=sum(s["active"]>0 for s in steps),
            mean_zero=st.mean(s["zero"] for s in steps)/8,draws=sum(s["n"] for s in steps),
            dev_best=state["best"],gradient=state["checks"]["action_norm"],
            peak_mib=max(s["peak_mib"] for s in steps),wall_steps=sum(s["step_s"] for s in steps))
    csvout(out/"train.csv",intervals)
    csvout(out/"validation.csv",dev)
    replace(out/"training.json",trainings)
    for t in table:
        print(t["split"],t["condition"],t["ok"],t["n"],t["calls"],t["invalid"],round(t["visual"],1))
    print("result sha256",fingerprint(out/"results.csv"))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("reports"))
    compute(parser.parse_args().out)
