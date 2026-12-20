"""Predeclared paired 50-batch experiment on the first-stage dev split."""
from collections import Counter
from pathlib import Path
from statistics import mean,stdev
from .rl_core import replace,fingerprint,summary
from .rl_gate import get
from .vp_full import scripts,read,ROOT,real,G,SAMPLING,LIMIT,SPLITS
from .vp_data import sha

BASE=Path("runs/rl2")
OLD=Path("runs/rl1")
COURSE=ROOT/"course-v1.jsonl"
ARMS={"A":0.,"B":.1,"L":.02,"F":.1}
SEEDS=(70000,170000,270000)
END=50
PLAN=BASE/"protocol.json"
SCHEDULE="80d0dbe0d3d8cba43fa45a7d9fb7c0e51c0a96eeab2a78623054ed034ef1281a"

def reused(arm,seed):
    return seed==SEEDS[0] and arm in ("A","B")

def path(arm,seed):
    assert arm in ARMS and seed in SEEDS
    return OLD/arm if reused(arm,seed) else BASE/f"{arm}-{seed}"

def credit(rows,arm):
    assert arm in ARMS and len(rows)%G==0
    for i in range(0,len(rows),G):
        group=rows[i:i+G]
        assert [r["draw"] for r in group]==list(range(G)) and len({r["id"] for r in group})==1
        fee=0. if arm=="F" and not any(r["correct"] for r in group) else ARMS[arm]
        rewards=[]
        for r in group:
            valid=r["reason"]=="answer"
            assert valid or not r["correct"]
            r["reward"]=float(r["correct"])-fee*int(bool(r["call"])) if valid else -.25
            rewards.append(r["reward"])
        mu=mean(rewards)
        sd=stdev(rewards)
        for r in group:
            r.update(mean=mu,std=sd,adv=(r["reward"]-mu)/(sd+.0001) if sd else 0.,
                     length=sum(t["generated"] for t in r["turns"]))

def dataset(name):
    p=ROOT/(name+".jsonl")
    assert name in ("train","validation") and fingerprint(p)==SPLITS[name][1]
    return read(p)

def design():
    assert fingerprint(COURSE)==SCHEDULE
    old=[get(OLD/k/"config.json") for k in "AB"]
    for k,v in zip("AB",old):
        assert v["arm"]==k and v["seed_base"]==SEEDS[0] and v["schedule"]==SCHEDULE
        assert v["seed"]==417 and v["batch"]==8 and v["group"]==4 and v["sampling"]==SAMPLING
        assert v["lr"]==1e-5 and v["rank"]==16 and v["limit"]==LIMIT and v["revision"]==real.REVISION
        for name,h in v["code"].items():
            assert fingerprint(Path("zoomrl",name+".py"))==h
    init=get(OLD/"A"/"parameters.json")["checks"]["init"]
    assert init==get(OLD/"B"/"parameters.json")["checks"]["init"]
    refs={k:{f:fingerprint(OLD/k/f) for f in [*(f"batch-{n:03}.json" for n in range(1,END+1)),
                       "dev-025.json","dev-050.json","config.json","s050/step.json"]} for k in "AB"}
    code={k:fingerprint(Path("zoomrl",k+".py")) for k in ("rl2","rl2_train","rl_train","rl_core","rl_gate","environment")}
    return dict(arms=ARMS,seed_bases=list(SEEDS),lora_init=init,schedule=SCHEDULE,steps=END,revision=real.REVISION,
       policy="F omits the zoom cost iff all four answers are wrong. Invalid stays -0.25.",
       train=dict(group=4,batch=8,lr=.00001,rank=16,alpha=32,seed_init=417,limit=LIMIT,sampling=SAMPLING),
       dev=[25,50],analysis="Compare 50 vs same seed B and A. Collapse = zero executed dev calls. "
       "Show raw correct, actual calls, invalid, action mix and visual tokens for every seed. "
       "Compare nondegenerate new variants on dev with K uniform forced branches, 1000 seeds, "
       "3000 paired bootstraps. No test-driven changes. One-sided 0<K<N required for trigger analysis.",
       refs=refs,code={**scripts(),**code})

def lock():
    BASE.mkdir(exist_ok=True,parents=True)
    spec=design()
    if PLAN.exists(): assert get(PLAN)["spec"]==spec
    else: replace(PLAN,dict(at=real.now(),spec=spec))
    return fingerprint(PLAN)

def order():
    for seed in SEEDS:
        for a in ("L","F","B","A"):
            if not reused(a,seed): yield a,seed

def mix(rows):
    ct=Counter()
    for i in range(0,len(rows),4):
        g=rows[i:i+4]
        n=sum(r["correct"] for r in g)
        calls=sum(bool(r["call"]) and r["reason"]=="answer" for r in g)
        direct=sum(not r["call"] and r["reason"]=="answer" for r in g)
        both=bool(calls and direct)
        ct.update(dict(mixed=int(0<n<4),both=int(both),both_mixed=int(both and 0<n<4),
            cost_only_candidates=int(not n and both and calls+direct==4),
            signal=int(g[0]["std"]>0),allwrong=int(not n)))
    return dict(ct)
