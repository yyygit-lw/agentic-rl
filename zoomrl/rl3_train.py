"""Resume the exact rl2. F-only. Never change an rl2 checkpoint."""
import resource,gc,statistics,shutil,hashlib
from time import perf_counter
import torch
from .rl3 import END,BASE,SEEDS,COURSE,before,folder,seal_train,real,get,replace,read,fingerprint
from .rl2 import credit,summary,mix,dataset
from .rl_train import tensor_sha,signature,save,backward
from .rl_core import build,generator,replay,validation
from .vp_full import prepare,start,play_batch,LIMIT

def train(seed,protocol):
    arm="F"
    root=folder(seed)
    root.mkdir(exist_ok=True,parents=True)
    cfg=root/"config.json"
    info=dict(arm=arm,seed_base=seed,protocol=protocol)
    if cfg.exists():assert get(cfg)==info
    else:replace(cfg,info)
    source=root if (root/"last.json").exists() else before(seed)
    prior=get(source/"last.json")
    prev=prior["step"]
    assert 50<=prev<=END and prev%25==0
    ckpt=source/prior["adapter"]
    assert fingerprint(ckpt/"adapter_model.safetensors")==prior["hash"]
    assert fingerprint(source/prior["optimizer"])==prior["opt_hash"]
    if prev==END:
        assert (root/"dev-200.json").exists()
        return
    print("START",arm,seed,real.now(),flush=True)
    started=real.now()
    bank={r["sample_id"]:r for r in dataset("train")}
    val=dataset("validation")
    steps=read(COURSE)[:END]
    assert all(len(set(x["ids"]))==8 and set(x["ids"])<=bank.keys() for x in steps)
    p,m=build(ckpt,True)
    trainable={k:v for k,v in m.named_parameters() if v.requires_grad}
    frozen={k:v for k,v in m.named_parameters() if not v.requires_grad}
    assert sum(v.numel() for v in trainable.values())==11796480
    assert all(".lora_" in k and "language_model.layers." in k for k in trainable)
    def frozen_hash():
        return hashlib.sha256("".join(tensor_sha(v.detach().reshape(-1)[:128]) for v in frozen.values()).encode()).hexdigest()
    def train_hash():
        return hashlib.sha256("".join(tensor_sha(v) for v in trainable.values()).encode()).hexdigest()
    opt=torch.optim.AdamW(trainable.values(),lr=1e-5,weight_decay=0.)
    gen=generator(p,m)
    t=bank[steps[0]["ids"][0]]
    h=start(prepare(t)[1],t["question"],"greedy")
    state=torch.load(source/prior["optimizer"],weights_only=True,map_location="cpu")
    assert state["step"]==prev
    opt.load_state_dict(state["state"])
    del state
    steps_seen={int(v["step"]) for v in opt.state.values()}
    updates=sum(get((before(seed) if i<=50 else root)/f"batch-{i:03d}.json")["info"]["gradient"]>0 for i in range(1,prev+1))
    assert steps_seen=={updates}
    assert signature(p,m,h)==prior["probe"] and gen([h],"greedy",[LIMIT])[0]==prior["answer"]
    checks,best=prior["checks"].copy(),prior["best"]
    assert checks["frozen"]==frozen_hash()
    for key in ("action_norm","step","id","draw","after","after_probe"):
        checks.pop(key,None)
    checks.update(reloaded=train_hash(),reloaded_at=prev,probe=signature(p,m,h))
    replace(root/f"resume-{prev:03}.json",dict(start=started,matched=True,updates=updates,
            weights=prior["hash"],optimizer=prior["opt_hash"],probe=prior["probe"]))
    print("RESUMED",seed,prev,updates,prior["hash"],flush=True)
    zeros=0
    for step in range(prev+1,END+1):
        tic=perf_counter()
        torch.manual_seed(seed+step)
        batch=[bank[x] for x in steps[step-1]["ids"]]
        images=[prepare(t) for t in batch]
        loaded=perf_counter()
        m.eval()
        gen.seconds=0
        rows=play_batch(batch,images,"box",gen)
        assert len(rows)==32 and all(r["id"]==batch[i//4]["sample_id"] for i,r in enumerate(rows))
        credit(rows,arm)
        sampled=perf_counter()
        active=[i for i,r in enumerate(rows) if r["adv"]]
        mark=next((i for i in active if rows[i]["call"] and rows[i]["reason"]=="answer"),None) if "action_norm" not in checks else None
        if mark is not None:
            active.remove(mark)
            active.insert(0,mark)
        m.train()
        opt.zero_grad(set_to_none=True)
        for i in active:
            r=rows[i]
            for k,(history,turn) in enumerate(replay(batch[i//4],images[i//4],r)):
                backward(p,m,history,turn,r,len(rows),i==mark)
                if i==mark and k==0:
                    grad=float(torch.nn.utils.clip_grad_norm_(trainable.values(),float("inf"),error_if_nonfinite=True))
                    assert grad>0 and all(v.grad is None for v in frozen.values())
                    checks.update(step=step,action_norm=grad,id=r["id"],draw=r["draw"])
        norm=float(torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True))
        if active:
            assert norm>0
            opt.step()
            zeros=0
        else:
            zeros+=1
            if zeros==5:print("CHECK: five consecutive empty batches",arm,seed,step,flush=True)
            if zeros>=10:raise RuntimeError("No advantage over ten batches")
        torch.cuda.synchronize()
        end=perf_counter()
        for full,view in images:
            full.close()
            view.close()
        if active and "after" not in checks:
            checks.update(after=train_hash(),after_probe=signature(p,m,h))
            assert checks["reloaded"]!=checks["after"] and checks["probe"]!=checks["after_probe"]
        log=dict(**summary(rows),step=step,seed=seed+step,arm=arm,gradient=norm,
             active=len(active)//4,zero=sum(g["std"]==0 for g in rows[::4]),mix=mix(rows),
             utility=statistics.mean(r["reward"] for r in rows),step_s=end-tic,io_s=loaded-tic,
             gen_s=gen.seconds,tool_env_s=sampled-loaded-gen.seconds,update_s=end-sampled,
             peak_mib=torch.cuda.max_memory_allocated()/2**20,
             host_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,at=real.now())
        assert log["invalid"]<32
        replace(root/f"batch-{step:03d}.json",dict(info=log,rows=rows))
        if step==prev+1 or step%5==0:print("STEP",arm,seed,step,log["calls"],log["ok"],round(norm,4),real.now(),flush=True)
        if step%25==0:
            assert checks["frozen"]==frozen_hash() and checks["action_norm"]>0
            m.eval()
            t0=perf_counter()
            predictions=validation(val,gen)
            dev=dict(**summary(predictions),step=step,elapsed=perf_counter()-t0)
            assert dev["n"]==150 and dev["invalid"]<150
            replace(root/f"dev-{step:03}.json",dict(info=dev,rows=predictions))
            if not best or (dev["ok"],-dev["calls"])>(best["ok"],-best["calls"]):best=dev
            print("DEV",arm,seed,step,dev,flush=True)
            save(root,step,p,m,opt,h,gen,dev,best,checks)
    print("DONE",arm,seed,real.now(),flush=True)


if __name__=="__main__":
    protocol=seal_train()
    print("LOCK",protocol,real.now(),flush=True)
    for seed in SEEDS:
        if shutil.disk_usage(BASE).free<8*2**30:raise RuntimeError("Check remaining disk")
        torch.cuda.reset_peak_memory_stats()
        train(seed,protocol)
        gc.collect()
        torch.cuda.empty_cache()
    print("TRAIN FINISHED",real.now())
