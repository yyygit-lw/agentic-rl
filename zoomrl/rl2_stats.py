"""Recompute every score and confidence interval without loading the model."""
from pathlib import Path
import argparse,copy,math,statistics,random
from collections import Counter
from datetime import datetime
from .rl2 import (ARMS,SEEDS,COURSE,END,PLAN,BASE,path,credit,mix,read,get,summary,fingerprint,
                  replace,reused)
from .rl2_eval import specs,spec,target,tasks,LOCK,act,real,canonical,LIMIT,visual_tokens
from .rl_metrics import paired,csvout,pct,stats,randomize

def verify_row(t,r,branch):
    assert r["id"]==t["sample_id"] and r["group"]==t["group"]
    assert r["mode"]==branch
    turns,c=r["turns"],r["call"]
    assert 0<sum(x["generated"] for x in turns)<=LIMIT
    assert all(x["generated"]==len(x["token_ids"]) and x["generated"]>0 for x in turns)
    v=visual_tokens(*r["preview_size"])
    assert max(r["preview_size"])==384 and turns[0]["visual"]==v
    assert 1<=len(turns)<=2
    if c:
        assert branch!="preview"
        assert act(turns[0],True)==("zoom",c["args"])
        assert c["rect"]==real.rectangle("box",c["args"],t["width"],t["height"])
        assert len(c["crop_sha256"])==64
        assert c["coverage"]==(real.coverage(c["rect"],t["bbox"]) if t["bbox"] else None)
        if len(turns)==2:assert turns[-1]["visual"]==v+visual_tokens(*c["size"])
        else:assert turns[0]["generated"]==LIMIT
    else:assert len(turns)==1 and branch!="forced"
    reason,pred=act(turns[-1],branch in ("box","greedy") and len(turns)==1)
    if reason=="zoom":reason,pred=("truncated" if c else "invalid_coordinates"),None
    assert (reason,pred)==(r["reason"],r["pred"])
    assert r["correct"]==(canonical(pred,r["group"])==canonical(t["answer"],r["group"]))

def seconds(a,b):return (datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()

def training():
    schedule=read(COURSE)[:END]
    from .rl2 import dataset
    bank={r["sample_id"]:r for r in dataset("train")}
    val=dataset("validation")
    lock=get(PLAN)["spec"]
    assert lock==spec_train()
    itr=[]
    dev=[]
    for seed in SEEDS:
        first=None
        for arm in ARMS:
            root=path(arm,seed)
            saved=get(root/"s050"/"step.json")
            params=get(root/"parameters.json")
            assert saved["checks"]["init"]==params["checks"]["init"]==lock["lora_init"]
            assert saved["checks"]["after"]!=lock["lora_init"] and saved["checks"]["action_norm"]>0
            if not reused(arm,seed):
                assert get(root/"config.json")==dict(arm=arm,seed_base=seed,protocol=fingerprint(PLAN))
                assert fingerprint(root/"s050"/"adapter_model.safetensors")==saved["hash"]
                assert saved==get(root/"last.json")
            for i,b in enumerate(schedule,1):
                doc=get(root/f"batch-{i:03}.json")
                z=doc["rows"]
                info=doc["info"]
                assert info["seed"]==seed+i and info["arm"]==arm and info["step"]==i
                assert len(z)==32 and [r["id"] for r in z[::4]]==b["ids"]
                if i==1:
                    ids=[[t["token_ids"] for t in r["turns"]] for r in z]
                    if first is None:first=ids
                    assert ids==first
                old=[(r["reward"],r["mean"],r["std"],r["adv"],r["length"]) for r in z]
                credit(z,arm)
                for r,expected in zip(z,old):
                    verify_row(bank[r["id"]],r,"box")
                    assert expected==(r["reward"],r["mean"],r["std"],r["adv"],r["length"])
                    assert sum(t.get("unmasked",0) for t in r["turns"])==(r["length"] if r["adv"] else 0)
                    assert abs(sum(t.get("surrogate",0) for t in r["turns"])+r["adv"]/32)<1e-6
                counts=mix(z)
                assert all(info[k]==v for k,v in summary(z).items())
                assert info["active"]==counts["signal"] and info["zero"]+info["active"]==8
                assert math.isfinite(info["gradient"]) and bool(info["gradient"])==bool(info["active"])
                itr.append(dict(arm=arm,seed=seed,batch=i,**summary(z),**counts,updated=int(info["active"]>0),
                    gradient=info["gradient"],seconds=info["step_s"],mib=info["peak_mib"]))
            for step in [25,50]:
                obs=get(root/f"dev-{step:03}.json")
                assert len(obs["rows"])==len(val)==150
                for t,r in zip(val,obs["rows"]):verify_row(t,r,"greedy")
                assert all(obs["info"][k]==v for k,v in summary(obs["rows"]).items())
                dev.append(dict(arm=arm,seed=seed,step=step,**stats(obs["rows"],False),
                            start=params["start"],end=saved["at"],wall_s=seconds(params["start"],saved["at"]),
                            reused=reused(arm,seed),sha256=saved["hash"]))
    return itr,dev

def spec_train():
    from .rl2 import design
    return design()

def counterfactual(d):
    free,forced,direct=d["free"],d["forced"],d["preview"]
    random_stats,draws=randomize(free=free,forced=forced,direct=direct)
    n=len(free)
    K=sum(bool(r["call"]) for r in free)
    policy=[b if a["call"] else c for a,b,c in zip(free,forced,direct)]
    expected=[(K*b["correct"]+(n-K)*c["correct"])/n for b,c in zip(forced,direct)]
    effect=paired([r["correct"] for r in policy],expected)
    rescue=sum(b["correct"] and not c["correct"] and bool(a["call"]) for a,b,c in zip(free,forced,direct))
    harmed=sum(not b["correct"] and c["correct"] and bool(a["call"]) for a,b,c in zip(free,forced,direct))
    assert sum(r["correct"] for r in policy)==sum(r["correct"] for r in direct)+rescue-harmed
    delta=random_stats["delta"]
    return dict(preview=sum(x["correct"] for x in direct),forced=sum(x["correct"] for x in forced),
        policy=sum(x["correct"] for x in policy),rescued=rescue,harmed=harmed,expected_ok=sum(expected),
        random_mc=random_stats["mean"]["ok"],random_sd=random_stats["sd"]["ok"],
        random_visual=random_stats["mean"]["visual"],free_pp=delta["pp"],free_lo=delta["lo"],free_hi=delta["hi"],
        trigger_pp=effect["pp"],trigger_lo=effect["lo"],trigger_hi=effect["hi"]),draws

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    assert get(LOCK)["spec"]==spec()
    steps,dev=training()
    csvout(out/"train.csv",steps)
    csvout(out/"dev.csv",dev)
    tables=[]
    randoms=[]
    scenes=[]
    for arm,seed,split in specs():
        item=get(target(arm,seed,split))
        key=item["key"]
        root=path(arm,seed)
        assert key==dict(lock=fingerprint(LOCK),arm=arm,seed=seed,step=END,split=split,
             weights=get(root/"s050"/"step.json")["hash"],dev_hash=fingerprint(root/"dev-050.json"))
        data=tasks(split)
        n=len(data)
        d=item["rows"]
        free=d["free"]
        if split=="validation":assert free==get(root/"dev-050.json")["rows"]
        for mode,rs in d.items():
            assert len(rs)==n==item["n"]
            for t,r in zip(data,rs):
                verify_row(t,r,"greedy" if mode=="free" else mode)
        k=sum(bool(r["call"]) for r in free)
        assert k==item["K"]
        label=dict(split=split,arm=arm,seed=seed)
        score=dict(**label,**stats(free,False),begin=item["begin"],end=item["end"],wall_s=seconds(item["begin"],item["end"]))
        if 0<k<n:
            metrics,draws=counterfactual(d)
            score.update(metrics)
            for r in draws:
                randoms.append(dict(**label,index=r["seed"],ok=r["ok"],calls=r["calls"],visual=r["visual"]))
        else:assert list(d)==["free"]
        tables.append(score)
        for i,r in enumerate(free):
            scenes.append(dict(**label,id=r["id"],group=r["group"],reason=r["reason"],correct=r["correct"],
                  called=bool(r["call"]),direct=d["preview"][i]["correct"] if "preview" in d else None,
                  forced=d["forced"][i]["correct"] if "forced" in d else None))
    csvout(out/"results.csv",tables)
    if randoms:csvout(out/"allocations.csv",randoms)
    csvout(out/"paired-scenes.csv",scenes)
    agg=[]
    for split in ("validation","test"):
        for arm in ARMS:
            group=[r for r in tables if (r["split"],r["arm"])==(split,arm)]
            if not group:continue
            assert len(group)==len(SEEDS)
            active=[r for r in group if "trigger_pp" in r]
            row=dict(split=split,arm=arm,collapse=sum(r["calls"]==0 for r in group),
                     saturated=sum(r["calls"]==r["n"] for r in group),interior=len(active))
            for k in ("ok","calls","accuracy","invalid","visual","call_rate","free_pp","trigger_pp"):
                vals=[r[k] for r in group if k in r]
                row[k]=statistics.mean(vals) if vals else None
                row[k+"_sd"]=statistics.stdev(vals) if len(vals)>1 else None
            agg.append(row)
            print(split,arm,[(t["ok"],t["calls"],round(t.get("trigger_pp",0),2)) for t in group])
    csvout(out/"aggregate.csv",agg)
    # For each resample, draw questions once and retain the paired training seeds.
    intervals=[]
    for split in ("validation","test"):
        pairs=[("F","L")]
        if split=="validation":pairs.extend([("L","B"),("F","B"),("A","B"),("L","A"),("F","A")])
        for a,b in pairs:
            for measure in ("called","correct"):
                vectors={}
                for arm in (a,b):
                    data=[r for r in scenes if r["arm"]==arm and r["split"]==split]
                    by_id={}
                    for r in data:by_id.setdefault(r["id"],[]).append(r[measure])
                    assert all(len(v)==3 for v in by_id.values())
                    vectors[arm]={k:sum(v)/3 for k,v in by_id.items()}
                assert vectors[a].keys()==vectors[b].keys()
                delta=paired(*[[vectors[c][i] for i in sorted(vectors[c])] for c in (a,b)])
                intervals.append(dict(split=split,pair=a+"-"+b,measure=measure,
                    **{k:v for k,v in delta.items() if k not in ("win","loss")}))
    csvout(out/"intervals.csv",intervals)
    replace(out/"summary.json",dict(aggregate=agg,tables=tables,intervals=intervals,
        train_hours=sum(t["wall_s"] for t in dev if t["step"]==50 and not t["reused"])/3600,
        eval_hours=sum(t["wall_s"] for t in tables)/3600))
    print("OK",fingerprint(out/"results.csv"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("reports/rl2"))
    run(p.parse_args().out)
