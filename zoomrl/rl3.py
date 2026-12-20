"""Immutable inputs for continuing the F arm. Original run folders stay read-only."""
from pathlib import Path
from .rl2 import SEEDS,COURSE,path,get,real,read,fingerprint,replace,lock,SCHEDULE

BASE=Path("runs/rl3")
PLAN=BASE/"train-lock.json"
END=200
PREV="91f429cedd782ffcd5b24245bfcec91df3d694dc2bfc8140e7eb45354a3c9a6a"

def before(seed):
    return path("F",seed)

def folder(seed):
    assert seed in SEEDS
    return BASE/f"F-{seed}"

def origin(seed):
    p=before(seed)
    state=get(p/"last.json")
    assert state==get(p/"s050/step.json") and state["step"]==50
    assert get(p/"config.json")==dict(arm="F",seed_base=seed,protocol=PREV)
    assert fingerprint(p/"s050/adapter_model.safetensors")==state["hash"]
    return dict(sha256=state["hash"],optimizer=state["opt_hash"],state=fingerprint(p/"last.json"))

def training_plan():
    assert lock()==PREV and fingerprint(COURSE)==SCHEDULE
    return dict(parent=PREV,arm="F",first=51,last=END,seeds=list(SEEDS),
                origins={str(s):origin(s) for s in SEEDS},schedule=SCHEDULE,
                checkpoints=list(range(75,201,25)),code={s:fingerprint(Path("zoomrl",s+".py")) for s in ("rl3","rl3_train")},
                goals="Compare free dev calls, hits, conditional reads every 25 steps. "
                      "Evaluate fixed F200 against F50 and original A/B at 200, old test plus disjoint fresh photos. "
                      "One call maximum. Same-count random trigger, 1000 allocations, 3000 paired bootstraps.")
def seal_train():
    BASE.mkdir(exist_ok=True,parents=True)
    spec=training_plan()
    if PLAN.exists():assert get(PLAN)["spec"]==spec
    else:replace(PLAN,dict(at=real.now(),spec=spec))
    return fingerprint(PLAN)
