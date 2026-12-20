"""One-pass V2 SFT and checkpoint helpers. The original v1 runs stay immutable."""
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import math
import os
from pathlib import Path
import time

from . import real
from .mix_index import ROOT, file_sha, read
from .mix_ready import MixCollator
from .rl_core import build, replace
from .sft_finetune import put, selected_logits

OUT = Path("runs/mix-v2")
SFT = OUT/"sft"
MANIFEST = "96fd9e5438cb870073218eccc9aecdf51fdde777fa7073e50b33b9023555c082"
PREFLIGHT = "90a4198dd95283d963ff991aa030b5f4eb136af234c0cf2936c2c91f2d692fa0"
N, BATCH, WARM, LR, SEED = 25707, 16, 30, 5e-5, 20261219
STEPS = math.ceil(N/BATCH)

def load(path):
    return json.loads(path.read_bytes())

def inputs(*names):
    assert __debug__ and file_sha(ROOT/"manifest.jsonl")==MANIFEST
    info=load(ROOT/"manifest.jsonl")
    for name in names:
        assert name in info["files"] and "test" not in name
        assert file_sha(ROOT/(name+".jsonl"))==info["files"][name]
    for script,digest in info["scripts"].items():
        assert file_sha(Path("zoomrl",script+".py"))==digest
    return info

def schedule(step):
    if not 1<=step<=STEPS:
        raise ValueError(step)
    if step<=WARM:
        return LR*step/WARM
    return LR*(.1+.45*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM))))

def protocol(micro):
    import torch, peft, transformers
    info=inputs("train")
    pre=load(ROOT/"preflight.jsonl")
    assert file_sha(ROOT/"preflight.jsonl")==PREFLIGHT and pre["manifest"]==MANIFEST
    assert pre["encoding"]==file_sha(ROOT/"encoding.jsonl") and pre["optimizer_steps"]==0
    assert load(ROOT/"encoding.jsonl")["training"]==info["files"]["train"]
    assert N==info["mixed"]["train"]["rows"]
    return dict(model="Qwen/Qwen3-VL-4B-Instruct",revision=real.REVISION,init="fresh LoRA",
            manifest=MANIFEST,train=info["files"]["train"],preflight=PREFLIGHT,seed=SEED,
            order="once in frozen shuffled order",batch=BATCH,micro=micro,examples=N,steps=STEPS,
            peak_lr=LR,warmup=WARM,schedule="linear then cosine to 10%",optimizer="AdamW, no decay",
            grad_clip=1.,epochs=1,precision="bf16",rank=16,alpha=32,trainable="language qkvo",
            loss="per example, split evenly between mean tool and answer NLL if both exist",
            torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,
            gpu=torch.cuda.get_device_name(0),
            code={k:file_sha(Path("zoomrl",k+".py")) for k in ("mix_train","mix_ready","rl_core","sft_finetune")})

def register(path,cfg):
    lock=path/"protocol.json"
    if lock.exists():
        assert load(lock)["config"]==cfg
    else:
        assert not (path/"last.json").exists()
        replace(lock,dict(config=cfg,at=real.now()))
    return file_sha(lock)

def save(path,m,opt,step,seen,tag):
    import torch
    folder=path/f"s{step:04d}"
    folder.mkdir(exist_ok=True)
    m.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
    last=path/"last.json"
    slot="optim1.pt" if last.exists() and load(last)["optimizer"]=="optim0.pt" else "optim0.pt"
    tmp=path/"optimizer.part"
    torch.save(dict(step=step,state=opt.state_dict()),tmp)
    tmp.replace(path/slot)
    meta=dict(step=step,seen=seen,protocol=tag,adapter=folder.name,hash=file_sha(folder/"adapter_model.safetensors"),
              config=file_sha(folder/"adapter_config.json"),optimizer=slot,opt_hash=file_sha(path/slot),at=real.now())
    replace(folder/"step.json",meta)
    replace(last,meta)
    print("CHECKPOINT",path.name,step,meta["hash"],real.now(),flush=True)

def restore(path,tag):
    meta=load(path/"last.json")
    assert meta["protocol"]==tag and meta["adapter"]==f's{meta["step"]:04d}'
    folder=path/meta["adapter"]
    assert load(folder/"step.json")==meta and file_sha(folder/"adapter_model.safetensors")==meta["hash"]
    assert file_sha(folder/"adapter_config.json")==meta["config"]
    assert meta["optimizer"] in ("optim0.pt","optim1.pt") and file_sha(path/meta["optimizer"])==meta["opt_hash"]
    return folder,meta

def restore_opt(path,opt,meta):
    import torch
    state=torch.load(path/meta["optimizer"],map_location="cpu",weights_only=True)
    assert state["step"]==meta["step"]
    opt.load_state_dict(state["state"])

def progress(path,step,start,end,seen,begin):
    rate=(time.monotonic()-begin)/(step-start)
    eta=datetime.now().astimezone()+timedelta(seconds=rate*(end-step))
    p=dict(step=step,total=end,seen=seen,seconds_per_step=round(rate,4),
           eta=eta.isoformat(timespec="seconds"),at=real.now())
    replace(path/"progress.json",p)
    return p

def finish(rows,tag):
    _,last=restore(SFT,tag)
    assert last["step"]==STEPS and last["seen"]==N
    metrics=[load(SFT/"metrics"/f"{j:04d}.json") for j in range(1,STEPS+1)]
    assert [k for z in metrics for k in z["ids"]]==[r["id"] for r in rows]
    assert all(z["step"]==j and z["lr"]==schedule(j) and z["grad"]>0 and
               z["answer_tokens"]>0 and math.isfinite(z["loss"]) for j,z in enumerate(metrics,1))
    replace(SFT/"complete.json",dict(**last,verified=real.now()))
    print("SFT_COMPLETE",STEPS,N,real.now(),flush=True)

def train(micro,resume):
    import torch
    from torch.nn.functional import cross_entropy
    cfg=protocol(micro)
    rows=read(ROOT/"train.jsonl")
    assert len(rows)==len({r["id"] for r in rows})==N
    SFT.mkdir(exist_ok=resume)
    (SFT/"metrics").mkdir(exist_ok=True)
    tag=register(SFT,cfg)
    adapter=last=None
    start=0
    if (SFT/"last.json").exists():
        assert resume
        adapter,last=restore(SFT,tag)
        start=last["step"]
        if start==STEPS:
            return finish(rows,tag)
        assert last["seen"]==start*BATCH
    print("SFT_START",start,STEPS,N,tag,real.now(),flush=True)
    p,m=build(adapter,train=True)
    named={k:v for k,v in m.named_parameters() if v.requires_grad}
    params=list(named.values())
    assert sum(v.numel() for v in params)==11796480
    assert all("language_model.layers." in k and ".self_attn." in k and ".lora_" in k for k in named)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    if last:
        restore_opt(SFT,opt,last)
    loader=torch.utils.data.DataLoader(rows[start*BATCH:],batch_size=micro,shuffle=False,
        num_workers=2,prefetch_factor=2,pin_memory=True,collate_fn=MixCollator(p),
        generator=torch.Generator().manual_seed(SEED))
    it=iter(loader)
    m.train()
    begin=time.monotonic()
    for step in range(start+1,STEPS+1):
        tic=time.monotonic()
        torch.manual_seed(SEED+step)
        lr=schedule(step)
        for g in opt.param_groups:
            g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        lo,hi=(step-1)*BATCH,min(step*BATCH,N)
        ids=[]
        stats=torch.zeros(5,device="cuda",dtype=torch.float32)
        for _ in range(math.ceil((hi-lo)/micro)):
            f,idx,y,w,action,keys=put(next(it))
            ids.extend(keys)
            logits=selected_logits(m,f,idx)
            ce=cross_entropy(logits.float(),y,reduction="none")
            loss=(ce*w).sum()/(hi-lo)
            with torch.no_grad():
                stats+=torch.stack((loss,(ce*action).sum(),action.sum(),(ce*~action).sum(),(~action).sum()))
            loss.backward()
            del f,logits,ce,loss
        assert ids==[r["id"] for r in rows[lo:hi]]
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert norm>0 and torch.isfinite(stats).all()
        opt.step()
        torch.cuda.synchronize()
        val,tool,nt,answer,na=stats.tolist()
        rec=dict(step=step,at=real.now(),ids=ids,loss=val,grad=norm,lr=lr,action_tokens=int(nt),
                 answer_tokens=int(na),action_nll=tool/max(nt,1),answer_nll=answer/na,
                 seconds=time.monotonic()-tic,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        replace(SFT/"metrics"/f"{step:04d}.json",rec)
        if step in (1,50,STEPS) or step%100==0:
            save(SFT,m,opt,step,hi,tag)
        prog=progress(SFT,step,start,STEPS,hi,begin)
        if step<=3 or step%10==0 or step==STEPS:
            print("SFT",step,hi,"loss",round(val,5),"grad",round(norm,4),"MiB",rec["peak_mib"],
                  "s/step",prog["seconds_per_step"],"eta",prog["eta"],real.now(),flush=True)
    assert next(it,None) is None
    finish(rows,tag)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--micro",type=int,choices=(1,2,4,8),default=8)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    if not __debug__:raise RuntimeError("Checks are required")
    os.umask(0o077)
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"sft.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args.micro,args.resume)
