"""Supplement specified on dev before the locked final test. Same controls, B25 only."""
import argparse,time
from .rl_core import build,generator,replace,fingerprint
from .rl_eval import BASE,DEST,prepare,data,single,get,real
from .rl_metrics import randomize,audit,stats,paired,csvout
from pathlib import Path
D=BASE/"early"
CK=BASE/"B"/"s025"
CONDITIONS=["free","preview","forced"]

def check():
    return dict(checkpoint=fingerprint(CK/"adapter_model.safetensors"),
                code={s:fingerprint(Path("zoomrl",s+".py")) for s in ("rl_eval","rl_core","rl_metrics","rl_early")},
                dev=get(BASE/"B"/"dev-025.json")["info"],modes=CONDITIONS,batch=1,
                rule="report B25 separately after B50 had zero dev calls",seed_count=1000,
                test=fingerprint(Path("data/public-cache/vp1/test.jsonl")))

def preregister():
    assert not (DEST/"freeze.json").exists()
    spec=check()
    assert spec["checkpoint"]==get(CK/"step.json")["hash"]
    assert 0<spec["dev"]["calls"]<150
    assert get(BASE/"B"/"dev-050.json")["info"]["calls"]==0
    D.mkdir(exist_ok=False)
    replace(D/"lock.json",dict(spec=spec,at=real.now()))
    print(get(D/"lock.json")["at"],fingerprint(D/"lock.json"))

def bench():
    import torch
    assert check()==get(D/"lock.json")["spec"]
    p,m=build(CK)
    gen=generator(p,m)
    sets=data()
    for mode in CONDITIONS:
        begin=real.now()
        for t in sets["validation"][:3]:
            single(t,prepare(t),mode,p,m,gen)
        rows=[]
        for i,t in enumerate(sets["test"]):
            part=D/"progress"/f"{mode}-{i:03}.json"
            part.parent.mkdir(exist_ok=True)
            if not part.exists():
                from .vp_calibrate import load_image
                full=load_image(t)
                torch.cuda.synchronize()
                tic=time.perf_counter()
                r=single(t,(full,real.resize(full,384)),mode,p,m,gen)
                torch.cuda.synchronize()
                r.update(ms=1000*(time.perf_counter()-tic),model="B25",split="test")
                replace(part,r)
                full.close()
            rows.append(get(part))
            if (i+1)%100==0: print(mode,i+1,real.now())
        replace(D/(mode+".json"),dict(rows=rows,begin=begin,end=real.now()))

def analyze():
    spec=get(D/"lock.json")
    assert check()==spec["spec"] and spec["at"]<get(DEST/"freeze.json")["at"]
    groups=[]
    for mode in CONDITIONS:
        rows=get(D/(mode+".json"))["rows"]
        assert len(rows)==300
        for t,r in zip(data()["test"],rows):
            assert r["mode"]==mode
            audit(t,r)
        groups.append(rows)
    rd,seeds=randomize(*groups)
    table=[dict(condition="B25."+mode,**stats(g)) for mode,g in zip(CONDITIONS,groups)]
    table.append(dict(condition="B25.random",**rd["mean"]))
    csvout(D/"seeds.csv",seeds)
    csvout(D/"results.csv",table)
    delta=paired(*[[r["correct"] for r in g] for g in groups[:2]])
    replace(D/"metrics.json",dict(table=table,random=rd,vs_direct=delta))
    print([(r["condition"],r["ok"],r["calls"]) for r in table],rd["delta"])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("lock","bench","analyze"))
    action=p.parse_args().command
    if action=="lock": preregister()
    elif action=="bench": bench()
    else: analyze()
