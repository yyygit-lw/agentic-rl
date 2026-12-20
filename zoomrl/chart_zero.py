"""Repeat ChartQA open training from scratch. Only the valid zoom cost changes."""
from pathlib import Path
from time import perf_counter
import gc
from .chart_eval import (armfunc,lock,load,data,OUT,prepare,real,replace,run_batch,build,
                         report,fingerprint,LIMIT,checkpoint)
from .vp_calibrate import start
from .vp_data import sha
from .rl2 import credit

ROOT=Path("runs/chart_zero")
PLAN=ROOT/"protocol.json"
PARENT="a5e6a81cd241ab5818aa0189b41f03ce38133dd5380a2f82de276d3bd2eeab24"

def zero_reward(rows):
    # The A rule assigns 1/0 to valid answers and -0.25 otherwise for any number of calls.
    credit(rows,"A")

def tokens(rows):
    return [(r["id"],r["draw"],[t["token_ids"] for t in r["turns"]],
             [c["crop_sha256"] for c in r["calls"]]) for r in rows]

def seal():
    assert lock(True)==PARENT
    spec=load(OUT/"open-lock.json")["spec"]
    spec["training"].update(arm="A",fee="0 for all zoom calls; invalid fixed -0.25")
    spec.pop("pilot")
    spec["parent"]=PARENT
    spec["code"]["chart_zero"]=fingerprint(Path("zoomrl/chart_zero.py"))
    spec["control"]=checkpoint("open")[1]
    spec["comparison"]="Fixed batch 50 vs previous open F and base; open greedy primary, preview and one-call secondary. Same 240 photos, paired 3000 resamples."
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():assert load(PLAN)["spec"]==spec
    else:replace(PLAN,dict(spec=spec,at=real.now()))
    return fingerprint(PLAN)

def train(protocol):
    import torch
    from .rl_train import backward,save,signature,tensor_sha
    root=ROOT
    play,factory,replay,_=armfunc(True)
    splits=data()
    dev=splits["val"]
    items=splits["train"]
    assert len(items)==400
    prior=load(root/"last.json") if (root/"last.json").exists() else None
    prev=prior["step"] if prior else 0
    ck=root/prior["adapter"] if prior else None
    if prior:
        assert fingerprint(ck/"adapter_model.safetensors")==prior["hash"]
        assert fingerprint(root/prior["optimizer"])==prior["opt_hash"]
        if prev==50:return
    p,m=build(ck,True)
    gen=factory(p,m)
    params=[v for v in m.parameters() if v.requires_grad]
    assert sum(v.numel() for v in params)==11796480
    assert all("language_model.layers." in k and "lora_" in k for k,v in m.named_parameters() if v.requires_grad)
    def train_hash():return sha("".join(tensor_sha(v) for v in params).encode())
    opt=torch.optim.AdamW(params,lr=1.e-5,weight_decay=0.)
    # Use a common diagnostic prompt for the checkpoint reload probe.
    probe=start(prepare(items[0])[1],items[0]["question"],"greedy")
    if prior:
        state=torch.load(root/prior["optimizer"],map_location="cpu",weights_only=True)
        assert state["step"]==prev and prior["probe"]==signature(p,m,probe)
        assert prior["answer"]==gen([probe],"greedy",[LIMIT])[0]
        opt.load_state_dict(state["state"])
        del state
        checks,best=prior["checks"],prior["best"]
        assert checks["protocol"]==protocol
    else:
        checks=dict(init=train_hash(),protocol=protocol,start=real.now())
        best=None
        assert checks["init"]==load(OUT/"open"/"last.json")["checks"]["init"]
    for step in range(prev+1,51):
        tic=perf_counter()
        torch.manual_seed(70000+step)
        tasks=items[8*(step-1):8*step]
        images=[prepare(t) for t in tasks]
        m.eval()
        rows=play(tasks,images,"box",gen)
        assert len(rows)==32 and all(r["id"]==tasks[i//4]["sample_id"] for i,r in enumerate(rows))
        if step==1:
            assert tokens(rows)==tokens(load(OUT/"open/batch-001.json")["rows"])
            print("FIRST BATCH MATCH",len(rows),flush=True)
        zero_reward(rows)
        active=[i for i,r in enumerate(rows) if r["adv"]]
        m.train()
        opt.zero_grad(set_to_none=True)
        for i in active:
            r=rows[i]
            for history,turn in replay(tasks[i//4],images[i//4],r):
                backward(p,m,history,turn,r,32)
            assert sum(t["unmasked"] for t in r["turns"])==r["length"]
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert bool(active)==bool(norm)
        if active:opt.step()
        torch.cuda.synchronize()
        for pair in images:
            for im in pair:im.close()
        info=dict(**report(rows),step=step,seed=70000+step,gradient=norm,
                  active=len(active),sec=perf_counter()-tic,mib=torch.cuda.max_memory_allocated()/2**20)
        replace(root/f"batch-{step:03d}.json",dict(info=info,rows=rows))
        if step==1 or step%5==0:print("TRAIN","zero",step,info["ok"],info["total"],info["multi"],len(active),real.now(),flush=True)
        if step%25==0:
            m.eval()
            checks["after"]=train_hash()
            assert checks["init"]!=checks["after"]
            pred=run_batch(dev,gen,"greedy",play)
            summary=dict(**report(pred),step=step)
            replace(root/f"val-{step:03d}.json",dict(info=summary,rows=pred))
            if not best or summary["ok"]>best["ok"]:best=summary
            save(root,step,p,m,opt,probe,gen,summary,best,checks)
            print("VALIDATE","zero",summary,real.now(),flush=True)


def evaluate(protocol):
    import torch
    ck=ROOT/"s050"
    digest=fingerprint(ck/"adapter_model.safetensors")
    last=load(ROOT/"last.json")
    assert last==load(ck/"step.json") and last["hash"]==digest and last["step"]==50
    p,m=build(ck)
    (ROOT/"eval").mkdir(exist_ok=True)
    tasks=data()["test"]
    for label,op,mode in [("preview",True,"preview"),("open",True,"greedy"),("one",False,"greedy")]:
        play,factory,_,_=armfunc(op)
        key=dict(model="zero",protocol=protocol,weights=digest,regime=label,split="test",mode=mode)
        path=ROOT/"eval"/(label+".json")
        if not path.exists():
            start=real.now()
            rows=run_batch(tasks,factory(p,m),mode,play)
            replace(path,dict(key=key,start=start,end=real.now(),info=report(rows),rows=rows))
        results=load(path)
        assert results["key"]==key and len(results["rows"])==240
        print("TEST",label,results["info"],real.now(),flush=True)

def main():
    import torch
    protocol=seal()
    print("ZERO LOCK",protocol,real.now(),flush=True)
    train(protocol)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(protocol)
    print("FINISHED zero",real.now(),flush=True)

if __name__=="__main__":main()
