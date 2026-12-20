"""One-call experiment and paired evaluation. The two arms share the same order and budgets."""
from pathlib import Path
import json,statistics as stats
from .chart_data import data,prepare,OUT,SIZES
from .rl_core import build,summary,generator,fingerprint,replace
from .vp_full import play_batch,G,LIMIT,SAMPLING,real

def load(p):return json.loads(p.read_bytes())

def armfunc(open_zoom):
    if open_zoom:
        from .chart_open import rollout,generate_open,replay_open,assign
        return rollout,generate_open,replay_open,assign
    from .rl_core import replay
    from .rl2 import credit
    return play_batch,generator,replay,lambda rows:credit(rows,"F")

def report(rows):
    def calls(r):return len(r["calls"]) if "calls" in r else int(bool(r["call"]))
    return dict(**summary(rows),total=sum(calls(r) for r in rows),multi=sum(calls(r)>1 for r in rows),
                maximum=max(calls(r) for r in rows))

def lock(open_zoom=False):
    names="chart_data chart_fetch chart_range chart_eval real vp_data vp_full vp_calibrate rl_core rl_train rl2 chart_train".split()
    if open_zoom:names.append("chart_open")
    protocol=dict(code={n:fingerprint(Path("zoomrl")/(n+".py")) for n in names},
        data={s:fingerprint(OUT/(s+".jsonl")) for s in SIZES},revision=real.REVISION,
        sample=SAMPLING,limit=LIMIT,training={"arm":"F","seed":70000,"steps":50,"batch":8,"group":4,
        "optimizer":"AdamW","lr":1e-5,"weight_decay":0,"lora_rank":16,"alpha":32,
        "fee":"0.10 per executed call when any in group correct; invalid fixed -0.25"},
        evaluation="greedy b12, strict normalized short answer, invalid wrong, test at fixed 50, no tuning",
        pilot="first 120 train, four random completions; same prompts and reward across training seeds",
        tool="repeated to total output budget" if open_zoom else "one",eval_batch=12)
    p=OUT/("open-lock.json" if open_zoom else "one-lock.json")
    if p.exists():assert load(p)["spec"]==protocol
    else:replace(p,dict(spec=protocol,at=real.now()))
    return fingerprint(p)

def run_batch(items,gen,mode,play,seed=402000):
    import torch
    rows=[]
    for i in range(0,len(items),12):
        tasks=items[i:i+12]
        images=[prepare(t) for t in tasks]
        torch.manual_seed(seed+i)
        rows+=play(tasks,images,mode,gen)
        for pair in images:
            for im in pair:im.close()
    assert len(rows)==len(items)*(G if mode=="box" else 1)
    return rows

def checkpoint(name):
    if name=="base":return None,real.REVISION
    assert name in ("one","open")
    folder=OUT/name/"s050"
    digest=fingerprint(folder/"adapter_model.safetensors")
    assert digest==load(folder/"step.json")["hash"]
    return folder,digest

def evaluate(name,regime,split,modes):
    import gc,torch
    op=regime=="open"
    tag=lock(op)
    tasks=data()[split]
    if split=="train":tasks=tasks[:120]
    ckpt,digest=checkpoint(name)
    path=OUT/"eval"
    path.mkdir(exist_ok=True)
    play,factory,_,_=armfunc(op)
    gen=None
    for mode in modes:
        key=dict(model=name,protocol=tag,weights=digest,regime=regime,split=split,mode=mode)
        f=path/f"{name}-{regime}-{split}-{mode}.json"
        if f.exists():
            result=load(f)
            assert result["key"]==key
        else:
            if gen is None:
                processor,model=build(ckpt)
                gen=factory(processor,model)
            start=real.now()
            rows=run_batch(tasks,gen,mode,play)
            info=report(rows)
            if mode=="box":
                outcomes=[sum(r["correct"] for r in rows[i:i+4]) for i in range(0,len(rows),4)]
                info.update(allwrong=outcomes.count(0),allright=outcomes.count(4),
                           mixed=sum(0<n<4 for n in outcomes))
            result=dict(key=key,start=start,end=real.now(),info=info,rows=rows)
            replace(f,result)
        print(f.name,result["info"],real.now(),flush=True)
    if gen is not None:
        del gen,processor,model
        gc.collect()
        torch.cuda.empty_cache()
