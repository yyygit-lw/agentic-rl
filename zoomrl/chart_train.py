"""Two sequential, fixed 50-batch comparisons in separate directories."""
import gc,argparse,statistics
from time import perf_counter
from .chart_eval import (armfunc,lock,load,data,evaluate,OUT,prepare,real,replace,
                         run_batch,build,report,fingerprint,LIMIT)
from .rl_train import backward,save,signature,tensor_sha
from .vp_calibrate import start
from .vp_data import sha

def train(regime):
    import torch
    op=regime=="open"
    root=OUT/regime
    root.mkdir(exist_ok=True)
    protocol=lock(op)
    play,factory,replay,score=armfunc(op)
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
        if op:assert checks["init"]==load(OUT/"one"/"last.json")["checks"]["init"]
    for step in range(prev+1,51):
        tic=perf_counter()
        torch.manual_seed(70000+step)
        tasks=items[8*(step-1):8*step]
        images=[prepare(t) for t in tasks]
        m.eval()
        rows=play(tasks,images,"box",gen)
        assert len(rows)==32 and all(r["id"]==tasks[i//4]["sample_id"] for i,r in enumerate(rows))
        score(rows)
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
        if step==1 or step%5==0:print("TRAIN",regime,step,info["ok"],info["total"],info["multi"],len(active),real.now(),flush=True)
        if step%25==0:
            m.eval()
            checks["after"]=train_hash()
            assert checks["init"]!=checks["after"]
            pred=run_batch(dev,gen,"greedy",play)
            summary=dict(**report(pred),step=step)
            replace(root/f"val-{step:03d}.json",dict(info=summary,rows=pred))
            if not best or summary["ok"]>best["ok"]:best=summary
            save(root,step,p,m,opt,probe,gen,summary,best,checks)
            print("VALIDATE",regime,summary,real.now(),flush=True)

def main(regime,only_probe):
    import torch
    print("LOCK",regime,lock(regime=="open"),real.now(),flush=True)
    evaluate("base",regime,"train",["box"])
    if regime=="one":evaluate("base","one","val",["preview","greedy"])
    else:evaluate("base","open","val",["greedy"])
    if only_probe:return
    if regime=="one":
        evaluate("base","one","test",["preview","greedy"])
    else:
        evaluate("base","open","test",["greedy"])
        evaluate("one","open","test",["greedy"])
    train(regime)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(regime,regime,"test",["preview","greedy"])
    if regime=="open":evaluate("open","one","test",["greedy"])
    print("FINISHED",regime,real.now(),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("regime",choices=["one","open"])
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    main(args.regime,args.probe)
