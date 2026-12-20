"""Three paired online runs, all starting from the same frozen V2 SFT."""
import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from . import chart_grpo_train as core, mix_policy as mp
from .chart_grpo import metrics
from .chart_open import replay_open
from .loc_data import DATA, RUN, N, dataset
from .loc_reward import ARMS, FREE_AREA, WEIGHT, measure, price

SEED = 920000
STEPS = N//mp.BA
MANIFEST = "3ad51fa16b637925c1ea4de1d75d0275dfebc325e834c0c5bdddf71e90bdbedf"
SFT_SHA = "010591f4c6c6e0dfa71936bb04a359ca05e4d4e619bf8b1a4ca3b9c84a7e5c57"


def settings():
    assert __debug__ and mp.file_sha(DATA/"manifest.json")==MANIFEST
    assert mp.checkpoint("sft")[1]==SFT_SHA and mp.LIMIT==128 and mp.G==4 and mp.BA==8
    cfg = mp.config(SFT_SHA)
    cfg["code"].update({n:mp.file_sha(Path("zoomrl",n+".py")) for n in
                        ("loc_data","loc_reward","loc_train","real","sft_io")})
    cfg.update(train="loc-v1",data=MANIFEST,questions=N,batches=STEPS,seed=SEED,
               weight=WEIGHT,free_area=FREE_AREA,arms=list(ARMS),
               rule="outcome minus cost; add bonus only for first crop on annotated prompts ending in a valid answer",
               bonus=["zero","coverage with area guard","same coverage times (1+Gaussian alignment)/2"],
               main="C vs A, dev rank_year accuracy and first-crop unique-nearest full coverage",
               secondary=["B vs A","C vs B","dev","native_dev","total calls","visual tokens"],
               selection="last batch only, one seed, no test access")
    return cfg


def checks():
    cfg=settings()
    train=dataset()
    sources={t["source"]:t for t in mp.read(mp.ROOT/"sources.jsonl") if t["split"]=="train"}
    for t in train:
        orig=sources[t["source"]]
        assert t["sha"]==orig["sha256"] and t["preview"]==orig["preview"]
    keys={t["source"] for t in train}
    assert len(keys)==N and not any(t["source"] in keys for k in mp.PANELS for t in mp.tasks(k))
    assert sum("geo" in t for t in train)==N//2
    print("CHECK",len(train),cfg["initial"],cfg["data"],mp.real.now(),flush=True)
    return cfg


def optimize(arm,p,m,batch,images,rows,params,opt):
    import torch
    core.check_rows(batch,images,rows)
    price(arm,batch,rows)
    m.train()
    opt.zero_grad(set_to_none=True)
    loss=delta=0.
    tokens=outside=active=0
    for task,pair,group in zip(batch,images,mp.groups(rows),strict=True):
        for r in group:
            if not r["adv"]:
                continue
            start=tokens
            for h,turn in replay_open(task,pair,r):
                value,k,d,c=core.per_turn(p,m,h,turn,r,len(rows))
                loss+=value
                tokens+=k
                delta+=d
                outside+=c
            assert tokens-start==r["length"]
            active+=1
    norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    assert math.isfinite(norm) and bool(norm)==bool(active)
    if active:
        opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return dict(active_trajectories=active,updated=bool(active),loss=loss,grad_norm=norm,
                supervised_tokens=tokens,mean_abs_logp_diff=delta/max(1,tokens),
                outside_clip=outside,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))


def batch_stats(batch,rows):
    pairs=[(t,r) for t,g in zip(batch,mp.groups(rows),strict=True) if "geo" in t for r in g]
    loc=[measure(t["geo"],r) for t,r in pairs]
    return dict(**metrics(rows),mean_reward=statistics.mean(r["reward"] for r in rows),
                year_ok=sum(r["correct"] for t,r in pairs),
                full=sum(x["full"] for x in loc),hit=sum(x["hit"] for x in loc),
                bonus=sum(r["loc_bonus"] for r in rows))


def first_check(arm,rows):
    if arm!="A":
        baseline=mp.load(RUN/"A"/"batch-0001.json")["rows"]
        for ref,r in zip(baseline, rows, strict=True):
            for key in ("id","draw","pred","calls","correct","reason"):
                assert r[key]==ref[key],key
            assert [a["token_ids"] for a in r["turns"]]==[a["token_ids"] for a in ref["turns"]]
    print("SAME_INITIAL_ROLLOUT",arm,len(rows),flush=True)


def train(arm):
    import torch
    path=RUN/arm
    path.mkdir(parents=True,exist_ok=True)
    tag=mp.register(path,dict(**settings(),arm=arm))
    items=dataset()
    source=mp.checkpoint("sft")[0]
    start=0
    if (path/"last.json").exists():
        source,last=mp.restore(path,tag)
        start=last["step"]
        if start==STEPS:return
    p,m,params=mp.init(source)
    opt=torch.optim.AdamW(params,lr=mp.LR,weight_decay=0.)
    if start:mp.restore_opt(path,opt,last)
    gen=mp.sampler(p,m)
    begin=time.monotonic()
    for step in range(start+1,STEPS+1):
        batch=items[(step-1)*mp.BA:step*mp.BA]
        m.eval()
        tic=time.monotonic()
        with mp.views(batch) as images:
            torch.manual_seed(SEED+step)
            rows=mp.collect(batch,images,gen,True)
            if step==1:first_check(arm,rows)
            sample=time.monotonic()-tic
            grad=optimize(arm,p,m,batch,images,rows,params,opt)
        stats=batch_stats(batch,rows)
        assert arm!="A" or stats["bonus"]==0
        mp.replace(path/f"batch-{step:04d}.json",dict(step=step,protocol=tag,seed=SEED+step,
            rows=rows,stats=stats,grad=grad,sample_seconds=sample,seconds=time.monotonic()-tic,at=mp.real.now()))
        if step in (1,STEPS) or step%25==0:mp.save(path,m,opt,step,step*mp.BA,tag)
        progress=mp.progress(path,step,start,STEPS,step*mp.BA,begin)
        print("TRAIN",arm,step,STEPS,"calls",stats["total"],"bonus",round(stats["bonus"],4),
              "norm",round(grad["grad_norm"],4),"s/batch",progress["seconds_per_step"],
              "ETA",progress["eta"],flush=True)


def audit(arm):
    path=RUN/arm
    assert mp.load(path/"protocol.json")["config"]==dict(**settings(),arm=arm)
    tag=mp.file_sha(path/"protocol.json")
    _,last=mp.restore(path,tag)
    assert last["step"]==STEPS and last["seen"]==N and last["hash"]!=SFT_SHA
    items=dataset()
    updates=0
    total_bonus=0.
    for step in range(1,STEPS+1):
        doc=mp.load(path/f"batch-{step:04d}.json")
        assert doc["protocol"]==tag and doc["step"]==step and doc["seed"]==SEED+step
        batch=items[(step-1)*mp.BA:step*mp.BA]
        rows=doc["rows"]
        if step==1:first_check(arm,rows)
        audit_rows=copy.deepcopy(rows)
        price(arm,batch,audit_rows)
        assert audit_rows==rows and batch_stats(batch,rows)==doc["stats"]
        assert doc["grad"]["updated"]==bool(doc["stats"]["active"])
        assert doc["grad"]["supervised_tokens"]==sum(r["length"] for r in rows if r["adv"])
        with mp.views(batch) as images:
            for t,pair,grp in zip(batch,images,mp.groups(rows),strict=True):
                for r in grp:mp.verify(t,r,pair,True,"box")
        updates+=int(doc["grad"]["updated"])
        total_bonus+=doc["stats"]["bonus"]
    assert updates>0 and (total_bonus>0)==(arm!="A")
    mp.replace(path/"complete.json",dict(**last,verified=mp.real.now(),updates=updates,draws=N*mp.G,
                                        bonus=total_bonus))
    print("AUDITED",arm,updates,total_bonus,mp.real.now(),flush=True)

def evaluate(arm):
    import torch
    path=RUN/arm
    tag=mp.file_sha(path/"protocol.json")
    adapter,last=mp.restore(path,tag)
    end=mp.load(path/"complete.json")
    assert all(end[k]==v for k,v in last.items())
    dest=RUN/"eval"/arm
    dest.mkdir(parents=True,exist_ok=True)
    signature=mp.register(dest,dict(arm=arm,weights=last["hash"],plan=tag,batch=mp.EVAL_BATCH,
                                    budget=mp.LIMIT,greedy=True))
    scores={}
    gen=None
    for panel in mp.PANELS:
        tasks=mp.tasks(panel)
        dr=dest/panel
        dr.mkdir(exist_ok=True)
        rows=[]
        for i in range(0,len(tasks),mp.EVAL_BATCH):
            sample=tasks[i:i+mp.EVAL_BATCH]
            file=dr/f"{i:04d}.json"
            with mp.views(sample) as images:
                if not file.exists():
                    if gen is None:
                        p,m=mp.build(adapter)
                        gen=mp.generate_open(p,m)
                    torch.manual_seed(402000+i)
                    mp.replace(file,dict(protocol=signature,rows=mp.collect(sample,images,gen,False)))
                doc=mp.load(file)
                assert doc["protocol"]==signature
                for t,r,pair in zip(sample,doc["rows"],images,strict=True):
                    mp.verify(t,r,pair,True,"greedy")
                rows.extend(doc["rows"])
            if not i or len(rows)%120==0:
                print("EVAL",arm,panel,len(rows),mp.real.now(),flush=True)
        scores[panel]=mp.detail(tasks,rows)
        mp.replace(dest/(panel+".json"),dict(protocol=signature,stats=scores[panel],rows=rows))
        print("SCORE",arm,panel,scores[panel]["overall"],mp.real.now(),flush=True)
    mp.replace(dest/"complete.json",dict(protocol=signature,weights=last["hash"],scores=scores,at=mp.real.now()))


def queue():
    cfg=checks()
    plan=mp.register(RUN,cfg)
    completed=[]
    def mark(stage,**kwargs):
        mp.replace(RUN/"queue.json",dict(stage=stage,finished=completed,plan=plan,pid=os.getpid(),
                                         at=mp.real.now(),**kwargs))
        print("STAGE",stage,mp.real.now(),kwargs,flush=True)
    stage="prepare"
    try:
        for arm in ARMS:
            for cmd in ("train","audit","eval"):
                stage=arm+"-"+cmd
                assert settings()==cfg
                mark(stage)
                subprocess.run([sys.executable,"-u","-m","zoomrl.loc_train",cmd,arm],check=True)
                completed.append(stage)
        mark("complete")
    except BaseException as exc:
        mark("failed",failed=stage,error=str(exc)[:500])
        raise


def status():
    for name in ["queue.json"]+[a+"/"+f for a in ARMS for f in ("progress.json","complete.json")]:
        f=RUN/name
        if f.exists():
            row=mp.load(f)
            print(name,{k:v for k,v in row.items() if k not in ("protocol","config","opt_hash","hash")})
    for arm in ARMS:
        for panel in mp.PANELS:
            f=RUN/"eval"/arm/(panel+".json")
            if f.exists(): print(arm,panel,mp.load(f)["stats"]["overall"])


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Assertions required")
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=("check","queue","status","train","audit","eval"))
    parser.add_argument("arm",choices=ARMS,nargs="?")
    args=parser.parse_args()
    if args.task=="check":checks()
    elif args.task=="status":status()
    elif args.task=="queue":
        RUN.mkdir(parents=True,exist_ok=True)
        with (RUN/"writer.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            queue()
    else:
        assert args.arm and mp.load(RUN/"protocol.json")["config"]==settings()
        {"train":train,"audit":audit,"eval":evaluate}[args.task](args.arm)
