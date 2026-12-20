"""Fixed paired evaluation for the continuation. No dev-based choice of models or tasks."""
import argparse,gc
from .rl3 import BASE,PLAN,SEEDS,END,folder,before,training_plan,fingerprint,replace,get,real
from .rl3_fresh import audit,FILE
from .rl2 import OLD
from .rl2_eval import run_batches,tasks,BATCH,target as cached
from .rl_core import build,generator,summary
from pathlib import Path

EVAL=BASE/"eval"
LOCK=EVAL/"lock.json"
NAMES=["base","A200","B200"]+[f"F{step}-{s}" for s in SEEDS for step in (50,200)]

def adapter(name):
    assert name in NAMES
    if name=="base":return None
    if not name.startswith("F"):return OLD/name[0]/"s200"
    tag,seed=name.split("-")
    return (before(int(seed))/"s050" if tag=="F50" else folder(int(seed))/"s200")

def digest(name):
    p=adapter(name)
    if not p:return real.REVISION
    h=fingerprint(p/"adapter_model.safetensors")
    assert h==get(p/"step.json")["hash"]
    return h

def plan():
    assert get(PLAN)["spec"]==training_plan()
    audit()
    return dict(training=fingerprint(PLAN),models=NAMES,primary="F200, fixed across seeds",
        fresh=fingerprint(FILE),batch=BATCH,test=fingerprint(Path("data/public-cache/vp1/test.jsonl")),
        existing={k:digest(k) for k in NAMES if not k.startswith("F200")},
        score="canonical exact, invalid counted wrong, hit = human box recall >=0.5",
        strategy="greedy free, preview disabled, constrained self-located forced. K uniform of N, 1000 seeds. "
           "Compare raw policy and common-branch replay to exact random expectation. K=0,N degenerate.",
        uncertainty="3000 paired bootstrap resamples by photo. Average the same photo over seeds before resampling.",
        diagnostics="Report marked calls, hits per call and correct per hit, plus forced model location and reading. "
           "Primary new photos, old 300 secondary. A/B at 200 only one common seed.",
        previous={str(s):fingerprint(cached("F",s,"test")) for s in SEEDS},
        code={n:fingerprint(Path("zoomrl",n+".py")) for n in
              ["rl3_eval","rl3_fresh","rl3_stats","rl2_eval","rl2_stats","rl_eval","rl_metrics","vp_fetch"]})

def seal():
    EVAL.mkdir(exist_ok=True,parents=True)
    spec=plan()
    if LOCK.exists():assert get(LOCK)["spec"]==spec
    else:replace(LOCK,dict(spec=spec,at=real.now()))
    print("EVAL LOCK",get(LOCK)["at"],fingerprint(LOCK),flush=True)

def destination(name,split):
    return EVAL/f"{name}_{split}.json"

def key(name,split):
    return dict(name=name,split=split,lock=fingerprint(LOCK),weights=digest(name))

def run(name):
    ck=adapter(name)
    p,m=build(ck)
    gen=generator(p,m)
    print("loaded",name,digest(name),real.now(),flush=True)
    for split,items in [("fresh",audit()),("test",tasks("test"))]:
        dest=destination(name,split)
        tag=key(name,split)
        if dest.exists():
            assert get(dest)["key"]==tag
            continue
        started=real.now()
        reuse=split=="test" and name.startswith("F50-")
        if reuse:
            prior=get(cached("F",int(name.split("-")[1]),"test"))
            assert prior["key"]["weights"]==tag["weights"]
            rows=prior["rows"]
            assert set(rows)=={"free","preview","forced"}
        else:
            rows={k if k!="greedy" else "free":v for k,v in
                  run_batches(p,m,gen,items,["greedy","preview","forced"]).items()}
        assert all(len(group)==len(items) for group in rows.values())
        assert summary(rows["forced"])["calls"]==len(items) and summary(rows["preview"])["calls"]==0
        replace(dest,dict(key=tag,start=started,end=real.now(),cached=reuse,rows=rows))
        print("evaluated",name,split,len(items),real.now(),flush=True)

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--seal",action="store_true")
    opts=args.parse_args()
    seal()
    if not opts.seal:
        import torch
        for seed in SEEDS:assert get(folder(seed)/"last.json")["step"]==END
        for name in NAMES:
            run(name)
            gc.collect()
            torch.cuda.empty_cache()
        print("evaluation complete",real.now())
