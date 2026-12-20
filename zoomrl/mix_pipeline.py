"""Serial stages after V2 SFT. A failed integrity check or subprocess stops the queue."""
import argparse
import fcntl
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from . import mix_policy as policy
from .mix_train import OUT, SFT, MANIFEST, file_sha, load, replace, real
from .sft_base_report import cluster_pair
from .rl_metrics import csvout

STAGES=("sft-dev","base-dev","grpo","audit","grpo-dev","summarize")
STATE=OUT/"queue.json"

def check_inputs():
    rows={s:policy.tasks(s) for s in policy.SIZES}
    train={t["source"] for t in rows["rl"]}
    assert all(train.isdisjoint(t["source"] for t in rows[k]) for k in policy.PANELS)
    assert policy.BA*(policy.END-1)+6==len(train)
    assert policy.G==4 and policy.LIMIT==128 and policy.COST==.01
    for key,items in rows.items():
        with policy.views(items[:2]+items[-2:]) as images:
            assert len(images)==4
        print("INPUTS",key,len(items),len({t["source"] for t in items}),flush=True)
    return policy.codes()

def summarize():
    tables=[]
    diffs=[]
    for key in policy.PANELS:
        items=policy.tasks(key)
        paired=[dict(q=t) for t in items]
        names=("base","sft","grpo")
        for name in names:
            path=policy.EVAL/name
            complete=load(path/"complete.json")
            assert complete["weights"]==policy.checkpoint(name)[1]
            d=load(path/(key+".json"))
            assert d["protocol"]==complete["protocol"]==file_sha(path/"protocol.json")
            assert d["stats"]==complete["scores"][key]==policy.detail(items,d["rows"])
            for e,r in zip(paired,d["rows"],strict=True):
                e[name]=r
            stats=d["stats"]
            for label,info in [("all",stats["overall"]),*stats["subsets"].items()]:
                tables.append(dict(model=name,panel=key,subset=label,**info,
                                   pair_count=stats["pair_count"] if label=="all" else "",
                                   pair_ok=stats["pair_ok"] if label=="all" else ""))
        for new,old in [("sft","base"),("grpo","sft"),("grpo","base")]:
            diffs.append(dict(panel=key,**cluster_pair(paired,new,old)))
    csvout(OUT/"scores.csv",tables)
    csvout(OUT/"paired.csv",diffs)
    selected=[OUT/"scores.csv",OUT/"paired.csv",OUT/"plan.json"]
    for path in (SFT,policy.POLICY):
        end=load(path/"complete.json")
        selected.extend(path/k for k in ["protocol.json","last.json","complete.json",end["optimizer"]])
        selected.extend((path/end["adapter"]).glob("*"))
    selected.extend((SFT/"metrics").glob("*.json"))
    selected.extend(policy.POLICY.glob("batch-*.json"))
    for name in names:
        selected.extend((policy.EVAL/name).glob("*.json"))
    tmp=OUT/"results.tar.part"
    with tarfile.open(tmp,"w") as tf:
        for p in sorted(selected):
            assert p.is_file() and not p.is_symlink()
            tf.add(p,arcname=p.relative_to(OUT.parent))
    tmp.replace(OUT/"results.tar")
    replace(OUT/"archive.json",dict(sha256=file_sha(OUT/"results.tar"),files=len(selected),at=real.now()))
    print("SUMMARY",diffs,flush=True)

def stage(name):
    plan=load(OUT/"plan.json")
    assert plan["code"]==policy.codes() and plan["queue"]==file_sha(Path(__file__))
    assert plan["sft"]==file_sha(SFT/"protocol.json")
    if name=="grpo":
        policy.train()
    elif name=="audit":
        policy.audit()
    elif name=="summarize":
        summarize()
    else:
        assert name in ("sft-dev","base-dev","grpo-dev")
        policy.evaluate(name.removesuffix("-dev"))

def status():
    for p in (STATE,SFT/"progress.json",policy.POLICY/"progress.json",OUT/"archive.json"):
        if p.exists():print(p,load(p))
    for model in ("base","sft","grpo"):
        p=policy.EVAL/model/"complete.json"
        if p.exists():
            for name,score in load(p)["scores"].items():
                print(model,name,score["overall"])

def queue():
    assert (OUT/"sft.lock").exists()
    plan=dict(manifest=MANIFEST,code=check_inputs(),queue=file_sha(Path(__file__)),
              sft=file_sha(SFT/"protocol.json"),stages=list(STAGES))
    cfg=load(SFT/"protocol.json")["config"]
    assert cfg["manifest"]==MANIFEST and cfg["code"]["mix_train"]==plan["code"]["mix_train"]
    plan_file=OUT/"plan.json"
    if plan_file.exists():assert load(plan_file)==plan
    else:replace(plan_file,plan)
    if STATE.exists() and load(STATE)["stage"]=="complete":
        status()
        return
    done=[]
    def mark(step,**extra):
        replace(STATE,dict(stage=step,finished=done,pid=os.getpid(),at=real.now(),**extra))
        print("STAGE",step,real.now(),extra,flush=True)
    current="waiting-sft"
    mark(current)
    try:
        # A training process holds this lock for its whole lifetime. Recheck its committed end marker.
        with (OUT/"sft.lock").open("a") as sft:
            fcntl.flock(sft,fcntl.LOCK_EX)
            policy.checkpoint("sft")
            assert plan["sft"]==file_sha(SFT/"protocol.json")
            for current in STAGES:
                mark(current)
                subprocess.run([sys.executable,"-u","-m","zoomrl.mix_pipeline",current],check=True)
                done.append(current)
        mark("complete")
    except BaseException as exc:
        mark("failed",failed=current,error=str(exc)[:500])
        raise

if __name__=="__main__":
    if not __debug__:raise RuntimeError("Checks are required")
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("queue","status","check",*STAGES))
    args=parser.parse_args()
    os.umask(0o077)
    if args.action=="status":status()
    elif args.action=="check":check_inputs()
    elif args.action=="queue":
        with (OUT/"pipeline.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            queue()
    else:stage(args.action)
