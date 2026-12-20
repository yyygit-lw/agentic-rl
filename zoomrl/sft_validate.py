"""Reload the final adapter and evaluate both modes on the same 888 dev prompts."""
from pathlib import Path
import math,statistics
from .sft_baseline import (BATCH as EVAL_BATCH,build,run,tasks,report,generate_open,
                           setting,OUT as BASE,real,load,replace,file_sha,ROOT,read)
from .sft_finetune import BATCH,STEPS,N,OUT,lr_at

MODES=("preview","greedy")

def audit_train():
    cfg=load(OUT/"protocol.json")["config"]
    assert cfg["code"]==file_sha(Path("zoomrl/sft_finetune.py"))
    assert cfg["base"]==setting()==load(BASE/"protocol.json")["setting"]
    assert cfg["train"]==file_sha(ROOT/"train.jsonl")
    assert cfg["steps"]==STEPS and cfg["batch"]==BATCH and cfg["examples"]==N
    last=load(OUT/"last.json")
    assert last["protocol"]==file_sha(OUT/"protocol.json")
    assert last["step"]==STEPS and last["seen"]==N
    path=OUT/last["adapter"]
    assert load(path/"step.json")==last
    assert last["config"]==file_sha(path/"adapter_config.json")
    assert last["hash"]==file_sha(path/"adapter_model.safetensors")
    assert last["opt_hash"]==file_sha(OUT/last["optimizer"])
    ids=[r["id"] for r in read(ROOT/"train.jsonl")]
    assert len(ids)==len(set(ids))==N
    logs=[]
    for i in range(1,STEPS+1):
        d=load(OUT/"metrics"/f"{i:04d}.json")
        assert d["ids"]==ids[(i-1)*BATCH:i*BATCH] and d["step"]==i and abs(d["lr"]-lr_at(i))<1e-12
        assert d["answer_tokens"]>=len(d["ids"])*2
        assert d["action_tokens"]+d["answer_tokens"]<=128*len(d["ids"])
        assert all(math.isfinite(d[k]) for k in ("loss","grad","action_nll","answer_nll"))
        assert d["grad"]>0
        logs.append(d)
    return last,logs

def evaluation_key(last,mode):
    assert mode in MODES
    return dict(adapter=last["hash"],protocol=last["protocol"],mode=mode,step=STEPS,
                reference=file_sha(BASE/(mode+".json")),script=file_sha(Path(__file__)))

def validate():
    import torch
    assert __debug__
    last,logs=audit_train()
    items=tasks()
    print("VERIFIED",N,STEPS,last["hash"],"loss first/last 50",
          *(round(statistics.mean(d["loss"] for d in block),4) for block in (logs[:50],logs[-50:])),
          real.now(),flush=True)
    p,m=build(OUT/last["adapter"])
    assert not any(x.requires_grad for x in m.parameters()) and not m.training
    policy=generate_open(p,m)
    for mode in MODES:
        key=evaluation_key(last,mode)
        folder=OUT/"eval"/mode
        folder.mkdir(exist_ok=True,parents=True)
        rows=[]
        for i in range(0,len(items),EVAL_BATCH):
            selected=items[i:i+EVAL_BATCH]
            f=folder/f"{i:04d}.json"
            if not f.exists():
                torch.manual_seed(402000+i)
                batch=run(selected,mode,policy,p.tokenizer)
                replace(f,dict(key=key,rows=batch,at=real.now()))
            doc=load(f)
            assert doc["key"]==key
            assert [r["id"] for r in doc["rows"]]==[t["sample_id"] for t in selected]
            rows+=doc["rows"]
            if not i or len(rows)%120==0:print("DEV",mode,len(rows),report(rows),real.now(),flush=True)
        assert len(rows)==888
        dest=OUT/"eval"/(mode+".json")
        data=dict(key=key,info=report(rows),rows=rows)
        if dest.exists():assert load(dest)==data
        else:replace(dest,data)
        print("DONE",mode,data["info"],file_sha(dest),real.now(),flush=True)
    print("EVAL_COMPLETE",real.now(),flush=True)

if __name__=="__main__":validate()
