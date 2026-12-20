"""Recompute training, tool, and matched-budget statistics without any model inference."""
import argparse,statistics,math,random,json
from pathlib import Path
from datetime import datetime
from .rl3 import (BASE,PLAN,SEEDS,END,COURSE,before,folder,get,read,replace,fingerprint)
from .rl3_eval import NAMES,LOCK,plan,adapter,key,destination,audit,tasks,cached
from .rl2 import dataset,credit,mix,summary
from .rl2_stats import verify_row,counterfactual,seconds
from .rl_metrics import csvout,stats,paired
from .rl_core import generator

def detail(rows,marked):
    # Human regions are only used for diagnostics. The policy never observes them.
    c=[r for r in rows if r["call"] and r["id"] in marked]
    hit=[r for r in c if r["call"]["coverage"]>=.5]
    values=stats(rows,timed=False)
    assert values["measured_calls"]==len(c) and values["hits"]==len(hit)
    return dict(**values,marked=len(marked),read=sum(r["correct"] for r in hit),
        success_with_call=sum(r["correct"] and bool(r["call"]) for r in rows),
        success_direct=sum(r["correct"] and not r["call"] for r in rows))

def learn(out):
    schedule=read(COURSE)
    assert len(schedule)==200
    train={t["sample_id"]:t for t in dataset("train")}
    val=dataset("validation")
    marked={t["sample_id"] for t in val if t["bbox"]}
    steps,dev,ledger=[],[],[]
    for seed in SEEDS:
        new=folder(seed)
        old=before(seed)
        start=get(new/"resume-050.json")
        st=get(old/"last.json")
        assert start["matched"] and start["optimizer"]==st["opt_hash"] and start["weights"]==st["hash"]
        assert start["probe"]==st["probe"] and get(new/"config.json")==dict(
            arm="F",seed_base=seed,protocol=fingerprint(PLAN))
        for step,batch in enumerate(schedule,1):
            source=old if step<=50 else new
            raw=get(source/f"batch-{step:03}.json")
            info,rows=raw["info"],raw["rows"]
            assert (info["arm"],info["seed"],info["step"])==("F",seed+step,step)
            assert len(rows)==32 and [r["id"] for r in rows[::4]]==batch["ids"]
            expected=[(r["reward"],r["mean"],r["std"],r["adv"],r["length"]) for r in rows]
            credit(rows,"F")
            for r,exp in zip(rows,expected):
                verify_row(train[r["id"]],r,"box")
                assert (r["reward"],r["mean"],r["std"],r["adv"],r["length"])==exp
                assert sum(t.get("unmasked",0) for t in r["turns"])==(r["length"] if r["adv"] else 0)
                assert abs(sum(t.get("surrogate",0) for t in r["turns"])+r["adv"]/32)<1e-6
            metrics=mix(rows)
            assert info["mix"]==metrics and all(info[k]==v for k,v in summary(rows).items())
            assert info["active"]==metrics["signal"] and info["active"]+info["zero"]==8
            assert math.isfinite(info["gradient"]) and bool(info["gradient"])==bool(info["active"])
            steps.append(dict(seed=seed,step=step,**summary(rows),**metrics,norm=info["gradient"],
               updated=int(info["gradient"]>0),sec=info["step_s"],mib=info["peak_mib"]))
            if step==50:assert start["updates"]==sum(r["updated"] for r in steps if r["seed"]==seed)
            if step%25:continue
            doc=get(source/f"dev-{step:03}.json")
            assert len(doc["rows"])==150
            for t,r in zip(val,doc["rows"]):verify_row(t,r,"greedy")
            assert all(doc["info"][k]==v for k,v in summary(doc["rows"]).items())
            if step>50:
                meta=get(new/f"s{step:03}"/"step.json")
                assert meta["dev"]==doc["info"] and meta["checks"]["action_norm"]>0
                assert meta["checks"]["frozen"]==st["checks"]["frozen"]
                assert meta["checks"]["after"]!=meta["checks"]["reloaded"]
            dev.append(dict(seed=seed,step=step,**detail(doc["rows"],marked)))
        end=get(new/"last.json")
        assert end["step"]==200 and end==get(new/"s200"/"step.json")
        assert end["hash"]==fingerprint(new/"s200"/"adapter_model.safetensors")
        ledger.append(dict(job=f"F-{seed}",start=start["start"],end=end["at"],
             wall_s=seconds(start["start"],end["at"]),checkpoint=end["hash"]))
    csvout(out/"steps.csv",steps)
    csvout(out/"dev.csv",dev)
    return steps,dev,ledger

def monitor(t,rows):
    a,p,z=rows["free"],rows["preview"],rows["forced"]
    K=sum(bool(r["call"]) for r in a)
    target=K/len(a)
    assert all(x["call"] for x in z) and all(not x["call"] for x in p)
    detail_rows=[]
    for task,r,b,c in zip(t,a,z,p):
        assert r["id"]==b["id"]==c["id"]==task["sample_id"]
        selected=b if r["call"] else c
        detail_rows.append(dict(id=r["id"],category=r["group"],actual=int(r["correct"]),
          call=int(bool(r["call"])),invalid=int(r["reason"]!="answer"),preview=int(c["correct"]),
          forced=int(b["correct"]),chosen=int(selected["correct"]),
          random=target*b["correct"]+(1-target)*c["correct"],
          coverage=(r["call"] or {}).get("coverage")))
    if 0<K<len(a):
        matched,draws=counterfactual(rows)
        assert all(r["calls"]==K for r in draws)
        assert abs(matched["expected_ok"]-sum(x["random"] for x in detail_rows))<1e-7
        return detail_rows,matched,draws
    return detail_rows,dict(expected_ok=sum(x["random"] for x in detail_rows)),[]

def contrast(v):
    result=paired(v,[0]*len(v))
    return {k:result[k] for k in ("n","pp","lo","hi")}

def intervals(allrows):
    out=[]
    for split in ("fresh","test"):
        grouped={name:allrows[split,name] for name in NAMES}
        ids=list(grouped["base"])
        def values(names,metric):
            return [statistics.mean(grouped[name][i][metric] for name in names) for i in ids]
        final=[f"F200-{s}" for s in SEEDS]
        early=[f"F50-{s}" for s in SEEDS]
        for new,old in ((final,early),(final,["base"]),(final[:1],["A200"]),(final[:1],["B200"])):
            for metric in ("actual","call","invalid"):
                delta=[a-b for a,b in zip(values(new,metric),values(old,metric))]
                out.append(dict(split=split,comparison=("F200 avg" if len(new)>1 else new[0])+" vs "+
                    ("F50 avg" if len(old)>1 else old[0]),metric=metric,**contrast(delta)))
        for names,title in ((final,"F200"),(early,"F50")):
            eligible=[name for name in names if 0<sum(values([name],"call"))<len(ids)]
            if not eligible:continue
            for metric in ("actual","chosen"):
                delta=[a-b for a,b in zip(values(eligible,metric),values(eligible,"random"))]
                out.append(dict(split=split,comparison=title+" vs random",metric=metric,
                                eligible=len(eligible),**contrast(delta)))
    return out

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    assert get(LOCK)["spec"]==plan()
    steps,dev,ledger=learn(out)
    allrows={}
    results,diagnosis,scenes,samples,categories=[],[],[],[],[]
    for split,items in [("fresh",audit()),("test",tasks("test"))]:
        marked={t["sample_id"] for t in items if t["bbox"]}
        for name in NAMES:
            packet=get(destination(name,split))
            assert packet["key"]==key(name,split)
            if packet["cached"]:
                assert name.startswith("F50-") and split=="test"
                assert packet["rows"]==get(cached("F",int(name.split("-")[1]),"test"))["rows"]
            else:
                ledger.append(dict(job=split+"/"+name,start=packet["start"],end=packet["end"],
                                   wall_s=seconds(packet["start"],packet["end"])))
            label=dict(split=split,model=name)
            rows=packet["rows"]
            assert set(rows)=={"free","preview","forced"}
            for mode,group in rows.items():
                assert len(group)==len(items)
                for task,r in zip(items,group):
                    verify_row(task,r,"greedy" if mode=="free" else mode)
                diagnosis.append(dict(**label,mode=mode,**detail(group,marked)))
            records,score,draws=monitor(items,rows)
            allrows[split,name]={r["id"]:r for r in records}
            results.append(dict(**label,**detail(rows["free"],marked),**score))
            for row in records:scenes.append(dict(**label,**row))
            for row in draws:samples.append(dict(**label,seed=row["seed"],ok=row["ok"],calls=row["calls"],visual=row["visual"]))
            for group in ("color","digits","word","count"):
                selected=[r for r in records if r["category"]==group]
                categories.append(dict(**label,category=group,n=len(selected),
                    **{k:sum(r[k] for r in selected) for k in ("actual","call","invalid","preview","forced")}))
    delta=intervals(allrows)
    csvout(out/"results.csv",results)
    csvout(out/"branches.csv",diagnosis)
    csvout(out/"scenes.csv",scenes)
    csvout(out/"categories.csv",categories)
    if samples:csvout(out/"random.csv",samples)
    csvout(out/"intervals.csv",delta)
    csvout(out/"duration.csv",ledger)
    replace(out/"summary.json",dict(results=results,intervals=delta,dev=dev,branches=diagnosis,
            train_h=sum(t["wall_s"] for t in ledger[:3])/3600,eval_h=sum(t["wall_s"] for t in ledger[3:])/3600,
            total_evaluations=sum(r["n"] for r in diagnosis),fresh_records=len(audit())))
    for t in results:
        print(t["split"],t["model"],t["ok"],t["calls"],t["invalid"],round(t["expected_ok"],2))
    print("VERIFIED",fingerprint(out/"results.csv"),real.now())

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("reports/rl3"))
    run(parser.parse_args().out)
