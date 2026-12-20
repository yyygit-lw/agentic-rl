"""Offline checks of training masks, repeated crops, rewards and paired results."""
import csv,json,statistics
from pathlib import Path
from collections import Counter
from .chart_eval import armfunc,checkpoint,data,OUT,prepare,real,load,report,lock
from .chart_open import act,canonical,visual_tokens,LIMIT
from .rl_metrics import paired,csvout
from .rl_core import fingerprint

R=Path("reports/chart1")

def calls(r):
    return r.get("calls",[r["call"]] if r["call"] else [])

def verify(t,r,pair,op,mode):
    full,view=pair
    assert t["sample_id"]==r["id"] and t["group"]==r["group"] and r["mode"]==mode
    assert list(view.size)==r["preview_size"]
    actions=calls(r)
    assert (actions[0] if actions else None)==r["call"]
    assert not actions or (mode!="preview" and (len(actions)<=1 or op))
    budget=LIMIT
    vis=visual_tokens(*view.size)
    allowed=0
    for j,turn in enumerate(r["turns"]):
        assert j==allowed
        assert vis==turn["visual"] and len(turn["token_ids"])==turn["generated"] and 0<turn["generated"]<=budget
        budget-=turn["generated"]
        reason,pred=act(turn,mode!="preview" and (op or not j))
        if reason=="zoom":
            rect=real.rectangle("box",pred,*full.size)
            if not rect:
                reason,pred="invalid_coordinates",None
            else:
                a=actions[j]
                tile=real.rgb(full,rect)
                assert a["rect"]==rect and a["args"]==pred and a["size"]==list(tile.size)
                assert real.digest(tile.tobytes())==a["crop_sha256"]
                vis+=visual_tokens(*tile.size)
                allowed+=1
                if not budget:reason,pred="truncated",None
    assert allowed==len(actions) and reason!="zoom"
    assert (reason,pred)==(r["reason"],r["pred"])
    assert (canonical(pred,t["group"])==canonical(t["answer"],t["group"]))==r["correct"]

def detail(rows):
    d=report(rows)
    return dict(**d,accuracy=d["ok"]/d["n"],call_rate=d["calls"]/d["n"],
        correct_multi=sum(r["correct"] for r in rows if len(calls(r))>=2),
        repeats=sum(len({tuple(c["rect"]) for c in calls(r)})<len(calls(r)) for r in rows))

def summarize():
    R.mkdir(exist_ok=True,parents=True)
    splits=data()
    by_id={t["sample_id"]:t for tasks in splits.values() for t in tasks}
    scores,train,steps=[],[],[]
    observations={}
    for arm in ("one","open"):
        op=arm=="open"
        spec=lock(op)
        source=OUT/arm
        last=load(source/"last.json")
        assert last["step"]==50 and last["checks"]["protocol"]==spec
        assert fingerprint(source/last["optimizer"])==last["opt_hash"]
        credit=armfunc(op)[3]
        allrows=[]
        for step in range(1,51):
            packet=load(source/f"batch-{step:03}.json")
            rows=packet["rows"]
            info=packet["info"]
            assert len(rows)==32 and info["step"]==step and info["seed"]==70000+step
            keys=("adv","reward","length","mean","std")
            expected=[[r[k] for k in keys] for r in rows]
            credit(rows)
            assert expected==[[r[k] for k in keys] for r in rows]
            for j,t in enumerate(splits["train"][8*(step-1):8*step]):
                pair=prepare(t)
                for r in rows[j*4:j*4+4]:
                    verify(t,r,pair,op,"box")
                    assert sum(v.get("unmasked",0) for v in r["turns"])==(r["length"] if r["adv"] else 0)
                    assert abs(sum(v.get("surrogate",0) for v in r["turns"])+r["adv"]/32)<1e-6
            assert all(info[k]==v for k,v in report(rows).items())
            assert info["active"]==sum(r["adv"]!=0 for r in rows)
            assert bool(info["active"])==bool(info["gradient"])
            steps.append({"regime":arm,**info})
            allrows.extend(rows)
            if step%25==0:
                dev=load(source/f"val-{step:03}.json")
                assert len(dev["rows"])==96
                for t,r in zip(splits["val"],dev["rows"]):verify(t,r,prepare(t),op,"greedy")
                scores.append(dict(model=arm+str(step),regime=arm,split="val",mode="greedy",**detail(dev["rows"])))
        groups=[allrows[i:i+4] for i in range(0,len(allrows),4)]
        actual=[t for t in steps if t["regime"]==arm]
        train.append(dict(regime=arm,**detail(allrows),
            active_questions=sum(any(r["adv"] for r in g) for g in groups),
            mixed=sum(0<sum(r["correct"] for r in g)<4 for g in groups),
            allwrong=sum(not any(r["correct"] for r in g) for g in groups),
            multi_active=sum(len(calls(r))>1 and r["adv"]!=0 for r in allrows),
            updates=sum(t["gradient"]>0 for t in actual),seconds=sum(t["sec"] for t in actual)))
    for f in sorted((OUT/"eval").glob("*.json")):
        record=load(f)
        k=record["key"]
        m,s,a,b=k["model"],k["split"],k["regime"],k["mode"]
        assert k["weights"]==checkpoint(m)[1] and k["protocol"]==fingerprint(OUT/(a+"-lock.json"))
        rows=record["rows"]
        tasks=splits[s][:120] if s=="train" else splits[s]
        each=4 if b=="box" else 1
        assert len(rows)==len(tasks)*each
        for i,t in enumerate(tasks):
            pair=prepare(t)
            for r in rows[i*each:i*each+each]:verify(t,r,pair,a=="open",b)
        assert all(record["info"][key]==value for key,value in report(rows).items())
        scores.append(dict(model=m,regime=a,split=s,mode=b,**detail(rows),
            **{key:record["info"][key] for key in ("mixed","allwrong","allright") if key in record["info"]}))
        if s=="test":observations[m+"-"+(a if b=="greedy" else "off")]=rows
    pairs=[]
    for x,y in [("one-one","base-one"),("base-open","base-one"),("one-open","one-one"),
                ("open-open","open-one"),("open-open","one-one"),("open-open","base-open"),
                ("one-off","base-off"),("open-off","base-off")]:
        u,v=observations[x],observations[y]
        assert [t["id"] for t in u]==[t["id"] for t in v]
        pairs.append(dict(new=x,old=y,**paired([r["correct"] for r in u],[r["correct"] for r in v])))
    for name,table in [("scores",scores),("train",train),("steps",steps),("paired",pairs)]:
        csvout(R/(name+".csv"),table)
    for r in scores:print(r["split"],r["model"],r["regime"],r["mode"],r["ok"],r["calls"],r["total"],r["multi"],r["invalid"],r["trunc"])
    for r in train:print(r)
    print("verified",len(by_id),fingerprint(R/"scores.csv"))
if __name__=="__main__":summarize()
