"""Single-epoch offline DPO over first zoom actions, then fixed greedy validation."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .chart_open import begin
from .dpo_data import DATA, RUN, dataset, mp
from .loc_train import SFT_SHA, settings
from .rl_core import encode

PAIRS_SHA="0e17cd5b21108f2a8c807a4008c9db76e6c12b6954f38d470da3bfaa3f0fee2d"
N, BATCH, BETA, LR, SEED = 311, 4, .1, 2e-6, 212620
END=math.ceil(N/BATCH)
EVAL=RUN/"eval"


def config():
    meta=mp.load(DATA/"manifest.json")
    assert mp.file_sha(DATA/"manifest.json")==PAIRS_SHA
    assert meta["sha"]==mp.file_sha(DATA/"pairs.json") and meta["n"]==N
    assert meta["code"]==mp.file_sha(Path("zoomrl/dpo_data.py"))
    base=settings()
    assert base["data"]==meta["train"] and base["initial"]==SFT_SHA
    assert mp.EVAL_BATCH==12 and mp.LIMIT==128
    return dict(pairs=PAIRS_SHA,reference=SFT_SHA,init=SFT_SHA,revision=mp.real.REVISION,
        first_zoom_only=True,seed=SEED,n=N,batch=BATCH,steps=END,beta=BETA,lr=LR,epochs=1,
        optimizer="AdamW, zero decay, max grad norm 1",trainable="language qkvo LoRA r16",
        loss="mean -logsigmoid(beta * (chosen - rejected - ref_chosen + ref_rejected)), action logp sums including EOS",
        primary="last vs SFT, dev 273 year QA and precise first zoom; bootstrap by image",
        secondary=["inner","outer","dev","native_dev","calls","invalid","visual tokens"],
        selection="one seed, last checkpoint only, no test evaluation",
        code={**base["code"],"dpo_data":meta["code"],"dpo_train":mp.file_sha(Path(__file__))})


def samples():
    # Strip all labels and metadata that are unnecessary for a model forward.
    lookup={t["sample_id"]:t for t in dataset() if "geo" in t}
    rows=[]
    for e in mp.load(DATA/"pairs.json"):
        t=lookup[e["id"]]
        q={k:t[k] for k in ("sample_id","question","source","preview","sha")}
        options=[{k:e[s][k] for k in ("tokens","text","inputs")} for s in ("chosen","rejected")]
        rows.append((q,options))
    assert len(rows)==len({t["source"] for t,_ in rows})==N
    ids={t["source"] for t,_ in rows}
    assert not any(t["source"] in ids for panel in mp.PANELS for t in mp.tasks(panel))
    return rows


def dpo_loss(scores,ref):
    import torch.nn.functional as F
    assert scores.shape==ref.shape and scores.ndim==2 and scores.shape[1]==2
    delta=scores-ref.detach()
    margin=delta[:,0]-delta[:,1]
    return -F.logsigmoid(BETA*margin).mean(),margin


def action_sums(logits,labels):
    """logits at the last prompt position predict the first action token."""
    import torch.nn.functional as F
    assert logits.shape[0]==labels.shape[0] and logits.shape[1]==labels.shape[1]+1
    return -F.cross_entropy(logits[:,:-1].float().transpose(1,2),labels,
                            reduction="none",ignore_index=-100).sum(1)


def logps(p,m,batch):
    import torch
    tasks=[t for t,_ in batch]
    actions=[a for _,options in batch for a in options]
    with mp.views(tasks) as images:
        histories=[begin(view,t["question"],"box") for t,(_,view) in zip(tasks,images,strict=True)
                   for _ in range(2)]
        b=encode(p,histories,"box")
    inputs=b["input_ids"]
    assert torch.equal(inputs[0::2],inputs[1::2])
    assert b["attention_mask"].sum(1).tolist()==[a["inputs"] for a in actions]
    assert (b["attention_mask"][:,-1]==1).all()
    assert len(b["image_grid_thw"])==len(actions)
    pad=p.tokenizer.pad_token_id
    eos=m.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    k=max(len(a["tokens"]) for a in actions)
    labels=torch.full((len(actions),k),-100,dtype=torch.long)
    for j,a in enumerate(actions):
        ids=a["tokens"]
        assert ids[-1] in stops and not stops.intersection(ids[:-1])
        assert p.tokenizer.decode(ids[:-1],skip_special_tokens=False)==a["text"]
        labels[j,:len(ids)]=torch.tensor(ids)
    active=labels!=-100
    b["input_ids"]=torch.cat([inputs,labels.masked_fill(~active,pad)],1)
    for key in ("attention_mask","mm_token_type_ids"):
        if key in b:
            x=b[key]
            b[key]=torch.cat([x,active.to(x) if key=="attention_mask" else x.new_zeros(active.shape)],1)
    logits=m(**b.to("cuda"),use_cache=False,logits_to_keep=k+1).logits
    scores=action_sums(logits,labels.to(logits.device)).reshape(-1,2)
    assert scores.isfinite().all()
    return scores


def scan(p,m,batches):
    import torch
    m.eval()
    with torch.no_grad():
        return torch.cat([logps(p,m,b) for b in batches]).tolist()


def train():
    import torch
    tag=mp.register(RUN,config())
    rows=samples()
    batches=[rows[i:i+BATCH] for i in range(0,N,BATCH)]
    ordered=[t["sample_id"] for t,_ in rows]
    start=0
    last=None
    adapter=mp.checkpoint("sft")[0]
    if (RUN/"last.json").exists():
        adapter,last=mp.restore(RUN,tag)
        assert last["seen"]==min(N,BATCH*last["step"])
        start=last["step"]
    p,m,params=mp.init(adapter)
    assert not any(isinstance(layer,torch.nn.Dropout) and layer.p for layer in m.modules())
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    if last:
        mp.restore_opt(RUN,opt,last)
    before=RUN/"reference.json"
    if not before.exists():
        assert start==0
        print("REFERENCE_START",mp.real.now(),flush=True)
        values=scan(p,m,batches)
        mp.replace(before,dict(tag=tag,ids=ordered,weights=SFT_SHA,values=values))
    ref=mp.load(before)
    assert ref["tag"]==tag and ref["weights"]==SFT_SHA and ref["ids"]==ordered
    frozen=torch.tensor(ref["values"],dtype=torch.float32,device="cuda")
    assert frozen.shape==(N,2) and torch.isfinite(frozen).all()
    print("REFERENCE_READY",N,mp.real.now(),flush=True)
    m.train()
    tic=time.monotonic()
    for i in range(start,END):
        step=i+1
        torch.manual_seed(SEED+step)
        opt.zero_grad(set_to_none=True)
        chunk=batches[i]
        policy=logps(p,m,chunk)
        target=frozen[i*BATCH:step*BATCH]
        loss,margin=dpo_loss(policy,target)
        if step==1:
            gap=(policy.detach()-target).abs().max().item()
            print("INITIAL_CHECK","gap",gap,"loss",loss.item(),flush=True)
            assert gap<.001 and abs(loss.item()-math.log(2))<1.e-4
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert math.isfinite(loss.item()) and norm>0
        if step==1:
            assert all(v.grad is None for v in m.parameters() if not v.requires_grad)
        opt.step()
        del policy
        torch.cuda.synchronize()
        ids=ordered[i*BATCH:step*BATCH]
        mp.replace(RUN/f"batch-{step:04d}.json",dict(tag=tag,step=step,ids=ids,
            loss=loss.item(),margin=margin.detach().tolist(),grad=norm,
            peak_mib=round(torch.cuda.max_memory_allocated()/2**20),at=mp.real.now()))
        if step in (1,END) or step%25==0:
            mp.save(RUN,m,opt,step,min(N,step*BATCH),tag)
        progress=mp.progress(RUN,step,start,END,min(N,step*BATCH),tic)
        if step==1 or step%5==0 or step==END:
            print("TRAIN",step,END,"loss",round(loss.item(),5),"norm",round(norm,4),progress["eta"],flush=True)
    _,last=mp.restore(RUN,tag)
    assert last["step"]==END and last["seen"]==N and last["hash"]!=SFT_SHA
    after=scan(p,m,batches)
    mp.replace(RUN/"fit.json",dict(tag=tag,ids=ordered,weights=last["hash"],values=after))
    metrics=[mp.load(RUN/f"batch-{i:04d}.json") for i in range(1,END+1)]
    assert [x for z in metrics for x in z["ids"]]==ordered
    assert all(z["tag"]==tag and z["step"]==i for i,z in enumerate(metrics,1))
    fit,delta=dpo_loss(torch.tensor(after),frozen.cpu())
    assert torch.isfinite(fit) and delta.abs().max()>0
    mp.replace(RUN/"complete.json",dict(**last,verified=mp.real.now(),ref_sha=mp.file_sha(before),
        fit_sha=mp.file_sha(RUN/"fit.json"),training_loss=fit.item(),improved=int((delta>0).sum())))
    print("TRAINED",mp.load(RUN/"complete.json"),flush=True)


def eval_config(end):
    return dict(weights=end["hash"],plan=end["protocol"],batch=mp.EVAL_BATCH,budget=mp.LIMIT,greedy=True)


def evaluate():
    import torch
    tag=mp.register(RUN,config())
    folder,last=mp.restore(RUN,tag)
    end=mp.load(RUN/"complete.json")
    assert last["step"]==END and all(end[k]==v for k,v in last.items())
    EVAL.mkdir(exist_ok=True)
    signature=mp.register(EVAL,eval_config(end))
    scores={}
    gen=None
    for panel in mp.PANELS:
        tasks=mp.tasks(panel)
        (EVAL/panel).mkdir(exist_ok=True)
        rows=[]
        for i in range(0,len(tasks),mp.EVAL_BATCH):
            sample=tasks[i:i+mp.EVAL_BATCH]
            file=EVAL/panel/f"{i:04d}.json"
            with mp.views(sample) as images:
                if not file.exists():
                    if gen is None:
                        p,m=mp.build(folder)
                        gen=mp.generate_open(p,m)
                    torch.manual_seed(402000+i)
                    mp.replace(file,dict(protocol=signature,rows=mp.collect(sample,images,gen,False)))
                doc=mp.load(file)
                assert doc["protocol"]==signature and len(doc["rows"])==len(sample)
                for t,r,pair in zip(sample,doc["rows"],images,strict=True):
                    mp.verify(t,r,pair,True,"greedy")
                rows.extend(doc["rows"])
            if not i or len(rows)%120==0:
                print("EVAL",panel,len(rows),mp.real.now(),flush=True)
        scores[panel]=mp.detail(tasks,rows)
        mp.replace(EVAL/(panel+".json"),dict(protocol=signature,stats=scores[panel],rows=rows))
        print("SCORE",panel,scores[panel]["overall"],mp.real.now(),flush=True)
    mp.replace(EVAL/"complete.json",dict(protocol=signature,weights=last["hash"],scores=scores,at=mp.real.now()))


def queue():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mp.register(RUN,config())
        for cmd in ("train","eval"):
            if cmd=="train" and (RUN/"complete.json").exists():
                continue
            print("STAGE",cmd,mp.real.now(),flush=True)
            subprocess.run([sys.executable,"-u","-m","zoomrl.dpo_train",cmd],check=True)
        print("DONE",mp.real.now(),flush=True)


if __name__=="__main__":
    os.umask(0o077)
    if not __debug__:raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","eval","queue"))
    mode=p.parse_args().mode
    {"train":train,"eval":evaluate,"queue":queue}[mode]()
