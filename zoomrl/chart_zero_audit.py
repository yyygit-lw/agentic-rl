"""Independently recompute the zero-fee comparison from saved trajectories."""
from pathlib import Path
from collections import Counter
import copy
from .chart_zero import seal,ROOT,OUT,PLAN,zero_reward,tokens,load,data,prepare,report,fingerprint,checkpoint
from .chart_open import assign
from .chart_report import verify,detail,calls
from .rl_metrics import paired,csvout

DEST=Path("reports/chart_zero")
CONTROL=OUT/"open"

def valid_training(row,zero):
    if row["reason"]!="answer":return -.25
    return float(row["correct"])-(0 if zero else .1)*len(calls(row))

def audit_train(splits,protocol):
    validation=[]
    training=[]
    windows=[]
    first=load(CONTROL/"batch-001.json")["rows"]
    assert tokens(first)==tokens(load(ROOT/"batch-001.json")["rows"])
    for name,root,scorer in [("fee",CONTROL,assign),("zero",ROOT,zero_reward)]:
        state=load(root/"last.json")
        assert state["step"]==50 and state==load(root/"s050/step.json")
        assert state["hash"]==fingerprint(root/"s050/adapter_model.safetensors")
        assert state["opt_hash"]==fingerprint(root/state["optimizer"])
        assert state["checks"]["init"]==load(CONTROL/"last.json")["checks"]["init"]
        assert state["checks"]["after"]!=state["checks"]["init"]
        assert state["checks"]["protocol"]==(protocol if name=="zero" else fingerprint(OUT/"open-lock.json"))
        allrows=[]
        updates=0
        for step in range(1,51):
            doc=load(root/f"batch-{step:03}.json")
            info,rows=doc["info"],doc["rows"]
            assert (info["step"],info["seed"],len(rows))==(step,70000+step,32)
            recorded=[(r["reward"],r["adv"],r["mean"],r["std"],r["length"]) for r in rows]
            scorer(rows)
            assert recorded==[(r["reward"],r["adv"],r["mean"],r["std"],r["length"]) for r in rows]
            for j,t in enumerate(splits["train"][8*(step-1):8*step]):
                images=prepare(t)
                group=rows[j*4:j*4+4]
                free=(name=="zero" or not any(r["correct"] for r in group))
                for r in group:
                    verify(t,r,images,True,"box")
                    assert r["reward"]==valid_training(r,free)
                    assert sum(v.get("unmasked",0) for v in r["turns"])==(r["length"] if r["adv"] else 0)
                    assert abs(sum(v.get("surrogate",0) for v in r["turns"])+r["adv"]/32)<1e-6
            assert all(info[k]==v for k,v in report(rows).items())
            assert info["active"]==sum(r["adv"]!=0 for r in rows)
            assert bool(info["active"])==bool(info["gradient"])
            updates+=int(bool(info["gradient"]))
            allrows.extend(rows)
            if step%10==0:
                windows.append(dict(arm=name,first=step-9,last=step,**detail(allrows[-320:])))
            if step%25==0:
                saved=load(root/f"val-{step:03}.json")
                assert len(saved["rows"])==len(splits["val"])==96
                for t,r in zip(splits["val"],saved["rows"]):verify(t,r,prepare(t),True,"greedy")
                assert all(saved["info"][k]==v for k,v in report(saved["rows"]).items())
                validation.append(dict(arm=name,step=step,**detail(saved["rows"])))
        groups=[allrows[i:i+4] for i in range(0,len(allrows),4)]
        active=sum(g[0]["std"]>0 for g in groups)
        replay=copy.deepcopy(allrows)
        zero_reward(replay)
        would_lose=sum(g[0]["std"]>0 and not replay[4*i]["std"] for i,g in enumerate(groups))
        both=[g for g in groups if {bool(calls(r)) for r in g if r["reason"]=="answer"}=={False,True}]
        mixed=lambda g:0<sum(r["correct"] for r in g)<4
        training.append(dict(arm=name,**detail(allrows),updates=updates,active_groups=active,
            mixed=sum(map(mixed,groups)),both=len(both),both_mixed=sum(map(mixed,both)),fee_only=would_lose,
            multi_active=sum(len(calls(r))>=2 and bool(r["adv"]) for r in allrows),
            active_trajectories=sum(r["adv"]!=0 for r in allrows)))
    return training,windows,validation

def evaluation(arm,mode):
    if arm=="zero":
        return load(ROOT/"eval"/(mode+".json"))
    source="open" if arm=="fee" else "base"
    label=mode if mode!="preview" else ("open" if arm=="fee" else "one")
    method="preview" if mode=="preview" else "greedy"
    return load(OUT/"eval"/f"{source}-{label}-test-{method}.json")

def audit():
    assert PLAN.exists()
    protocol=seal()
    splits=data()
    training,windows,validation=audit_train(splits,protocol)
    records={}
    results=[]
    pairs=[]
    for arm in ("base","fee","zero"):
        for mode in ("preview","one","open"):
            packet=evaluation(arm,mode)
            rows=packet["rows"]
            key=packet["key"]
            assert key["split"]=="test" and key["mode"]==("preview" if mode=="preview" else "greedy")
            if arm=="zero":
                assert key["protocol"]==protocol and key["regime"]==mode
                assert key["weights"]==load(ROOT/"last.json")["hash"]
            else:
                assert key["weights"]==checkpoint("open" if arm=="fee" else "base")[1]
                assert key["protocol"]==fingerprint(OUT/(key["regime"]+"-lock.json"))
            assert len(rows)==len(splits["test"])==240
            for t,r in zip(splits["test"],rows):verify(t,r,prepare(t),mode=="open",key["mode"])
            assert all(packet["info"][k]==v for k,v in report(rows).items())
            results.append(dict(arm=arm,mode=mode,**detail(rows)))
            records[arm+"-"+mode]=rows
    for a,b in [("zero-open","fee-open"),("zero-open","base-open"),("zero-open","zero-preview"),
                ("zero-open","zero-one"),("zero-preview","fee-preview"),("zero-one","fee-one")]:
        for metric in ("correct","call","invalid"):
            def score(row):
                if metric=="call":return bool(calls(row))
                if metric=="invalid":return row["reason"]!="answer"
                return row["correct"]
            pairs.append(dict(new=a,old=b,metric=metric,**paired(list(map(score,records[a])),list(map(score,records[b])))))
    DEST.mkdir(exist_ok=True,parents=True)
    for name,table in (("scores",results),("paired",pairs),("train",training),("windows",windows),("validation",validation)):
        csvout(DEST/(name+".csv"),table)
        print("CHECKED",name,fingerprint(DEST/(name+".csv")))
    for r in results:print(r["arm"],r["mode"],r["ok"],r["calls"],r["total"],r["multi"],r["invalid"])
    print("PAIRED",pairs[0])
    print("AUDIT OK")
if __name__=="__main__":audit()
