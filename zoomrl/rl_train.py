"""One on-policy GRPO iteration per batch. Single GPU. Fixed seeds per step."""
import argparse,json,resource,statistics,os
from pathlib import Path
from time import perf_counter as clock
import torch,transformers,peft
from .vp_full import scripts,prepare,play_batch,data,ROOT,read,real,sha,SPLITS,G,SAMPLING,LIMIT,start
from .rl_core import build,generator,replay,encode,assign,validation,summary,replace,fingerprint
COURSE=ROOT/"course-v1.jsonl"
BASE=Path("runs/rl1")
INIT=417

def tensor_sha(t):
    return sha(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())

def signature(p,m,h):
    with torch.no_grad():
        m.eval()
        batch=encode(p,[h],"greedy").to("cuda")
        x=m(**batch,use_cache=False,logits_to_keep=1).logits[0,-1]
        return dict(hash=tensor_sha(x),top=int(x.argmax()),logit=float(x.max()))

def backward(p,m,h,t,r,total,check=False):
    b=encode(p,[h],"box")
    n=b["input_ids"].shape[1]
    assert n==t["input_tokens"] and int((b["input_ids"]==m.config.image_token_id).sum())==t["visual"]
    ids=torch.tensor([t["token_ids"]])
    L=ids.shape[1]
    if check:
        t["audit_prompt_ids"]=b["input_ids"][0].tolist()
        t["audit_image_grid"]=b["image_grid_thw"].tolist()
        t["audit_pixels"]=tensor_sha(b["pixel_values"])
    b["input_ids"]=torch.cat((b["input_ids"],ids),dim=1)
    for key,val in (("attention_mask",1),("mm_token_type_ids",0)):
        if key in b:
            b[key]=torch.cat((b[key],b[key].new_full((1,L),val)),dim=1)
    # Last L+1 logits start at n-1. No loss on history or image/tool tokens.
    logits=m(**b.to("cuda"),use_cache=False,logits_to_keep=L+1).logits[0,:-1].float()
    assert logits.shape[0]==L
    logp=logits.log_softmax(-1).gather(-1,ids.to("cuda").T).flatten()
    ratio=(logp-logp.detach()).exp()
    a=r["adv"]
    loss=-torch.minimum(a*ratio,a*ratio.clamp(.8,1.2)).sum()/(total*r["length"])
    assert torch.isfinite(loss)
    if check: logp.retain_grad()
    loss.backward()
    t.update(logp_sum=logp.detach().sum().item(),surrogate=loss.item(),unmasked=L)
    if check:
        t.update(dloss_dlogp=logp.grad[0].item())
        assert abs(t["dloss_dlogp"]+a/(total*r["length"]))<1e-6

def save(out,step,p,m,opt,h,probe,dev,best,checks):
    folder=out/f"s{step:03d}"
    folder.mkdir(exist_ok=True)
    m.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
    tmp=out/"optimizer.part"
    torch.save({"step":step,"state":opt.state_dict()},tmp)
    state=out/f"optimizer-{step%2}.pt"
    # Use the other slot even if the previous step was an even multiple away.
    prev=out/"last.json"
    if prev.exists() and json.loads(prev.read_text())["optimizer"]==state.name:
        state=out/f"optimizer-{1-step%2}.pt"
    tmp.replace(state)
    model_hash=fingerprint(folder/"adapter_model.safetensors")
    meta=dict(step=step,adapter=folder.name,hash=model_hash,optimizer=state.name,
              opt_hash=fingerprint(state),probe=signature(p,m,h),answer=probe([h],"greedy",[LIMIT])[0],
              dev=dev,best=best,checks=checks,at=real.now())
    replace(folder/"step.json",meta)
    replace(prev,meta)
    print("saved",step,model_hash,meta["probe"],flush=True)

def run(args):
    start_at=real.now()
    out=BASE/args.name
    out.mkdir(parents=True,exist_ok=args.resume)
    assert args.name in ("A","B","pilot")
    arm="A" if args.name=="A" else "B"
    splits=data()
    bank={t["sample_id"]:t for t in splits["train"]}
    course=read(COURSE)
    assert len(course)==200 and all(len(set(g["ids"]))==8 and set(g["ids"])<=bank.keys() for g in course)
    cfg=dict(arm=arm,revision=real.REVISION,seed=INIT,sampling=SAMPLING,limit=LIMIT,
             schedule=fingerprint(COURSE),splits=SPLITS,steps=25 if args.name=="pilot" else 200,
             seed_base=90000 if args.name=="pilot" else 70000,batch=8,group=G,lr=1.e-5,rank=16,
             alpha=32,kl=0,reference=False,clip=.2,eps=1.e-4,updates_per_rollout=1,
             eval_interval=25,torch=torch.__version__,peft=peft.__version__,transformers=transformers.__version__,
             gpu=torch.cuda.get_device_name(),code={**scripts(),**{k:fingerprint(Path("zoomrl",k+".py"))
                for k in ("rl_core","rl_train","rl_data","environment")}})
    end=args.stop or cfg["steps"]
    assert end<=cfg["steps"]
    prev=0
    adapter=None
    checks={}
    best=None
    if args.resume:
        assert json.loads((out/"config.json").read_text())==json.loads(json.dumps(cfg))
        state=json.loads((out/"last.json").read_text())
        prev=state["step"]
        adapter=out/state["adapter"]
        best=state["best"]
        checks=state["checks"]
        assert prev<end and fingerprint(adapter/"adapter_model.safetensors")==state["hash"]
        assert fingerprint(out/state["optimizer"])==state["opt_hash"]
    else:
        replace(out/"config.json",cfg)
    print("start",start_at,arm,prev,end,flush=True)
    p,m=build(adapter,True)
    params={n:v for n,v in m.named_parameters() if v.requires_grad}
    assert params and all("language_model.layers." in n and ".lora_" in n and "visual" not in n for n in params)
    opt=torch.optim.AdamW(params.values(),lr=cfg["lr"],weight_decay=0.)
    gen=generator(p,m)
    t0=bank[course[0]["ids"][0]]
    h=start(prepare(t0)[1],t0["question"],"greedy")
    frozen={n:v for n,v in m.named_parameters() if not v.requires_grad}
    def frozen_sig():
        return sha("".join(tensor_sha(v.detach().reshape(-1)[:128]) for v in frozen.values()).encode())
    initial=frozen_sig()
    def param_sig():
        return sha("".join(tensor_sha(v) for v in params.values()).encode())
    if args.resume:
        s=torch.load(out/state["optimizer"],map_location="cpu",weights_only=True)
        assert s["step"]==prev
        opt.load_state_dict(s["state"])
        del s
        assert signature(p,m,h)==state["probe"] and gen([h],"greedy",[LIMIT])[0]==state["answer"]
        assert initial==checks["frozen"]
        replace(out/f"resume-{prev}.json",dict(at=start_at,reloaded=True,step=prev,probe=state["probe"]))
        print("verified reload",prev,flush=True)
    else:
        checks.update(frozen=initial,init=param_sig(),probe=signature(p,m,h))
        replace(out/"parameters.json",dict(names=list(params),count=sum(v.numel() for v in params.values()),
             total=sum(v.numel() for v in m.parameters()),checks=checks,start=start_at))
    if args.name=="pilot" and not prev:
        t=bank[course[0]["ids"][1]]
        hs=[start(prepare(t)[1],t["question"],"box") for _ in range(2)]
        replace(out/"smoke2.json",gen(hs,"box",[LIMIT]*2))
    zeros=0
    for step in range(prev+1,end+1):
        tic=clock()
        g=course[step-1]
        seed=cfg["seed_base"]+step
        torch.manual_seed(seed)
        tasks=[bank[k] for k in g["ids"]]
        imgs=[prepare(t) for t in tasks]
        ready=clock()
        m.eval()
        gen.seconds=0
        rows=play_batch(tasks,imgs,"box",gen)
        assert len(rows)==32 and all(r["id"]==tasks[i//G]["sample_id"] for i,r in enumerate(rows))
        assign(rows,arm)
        generated=clock()
        m.train()
        opt.zero_grad(set_to_none=True)
        active=[i for i,r in enumerate(rows) if r["adv"]]
        audit=next((i for i in active if rows[i]["call"] and rows[i]["reason"]=="answer"
                    and len(rows[i]["turns"])==2),None) if "action_norm" not in checks else None
        if audit is not None:
            active.remove(audit)
            active.insert(0,audit)
        for i in active:
            r=rows[i]
            for j,(hist,t) in enumerate(replay(tasks[i//G],imgs[i//G],r)):
                backward(p,m,hist,t,r,len(rows),i==audit)
                if i==audit and j==0:
                    norm=float(torch.nn.utils.clip_grad_norm_(params.values(),float("inf"),error_if_nonfinite=True))
                    assert norm>0 and all(v.grad is None for v in frozen.values())
                    checks.update(action_norm=norm,step=step,id=r["id"],draw=r["draw"])
                    print("action gradient",step,r["id"],r["draw"],norm)
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
        if active:
            assert norm>0
            opt.step()
            zeros=0
        else:
            zeros+=1
            if zeros>=5: raise RuntimeError("five consecutive empty batches")
        torch.cuda.synchronize()
        updated=clock()
        for pair in imgs:
            for im in pair: im.close()
        if active and "after" not in checks:
            checks.update(after=param_sig(),after_probe=signature(p,m,h))
            assert checks["init"]!=checks["after"] and checks["probe"]!=checks["after_probe"]
        info=dict(**summary(rows),step=step,seed=seed,arm=arm,active=len(active)//4,
             zero=sum(r["std"]==0 for r in rows[::G]),gradient=norm,
             utility=statistics.mean(r["reward"] for r in rows),
             surrogate=sum(t.get("surrogate",0.) for r in rows for t in r["turns"]),
             io_s=ready-tic,gen_s=gen.seconds,tool_env_s=generated-ready-gen.seconds,
             update_s=updated-generated,step_s=updated-tic,
             peak_mib=torch.cuda.max_memory_allocated()/2**20,host_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             at=real.now())
        assert info["invalid"]<32
        replace(out/f"batch-{step:03d}.json",dict(info=info,rows=rows))
        print("step",step,"correct/calls/invalid/active",info["ok"],info["calls"],info["invalid"],info["active"],
              "norm",round(norm,4),"sec",round(info["step_s"],2),"MiB",round(info["peak_mib"]),flush=True)
        if step%25==0 or step==end:
            assert initial==frozen_sig() and "after" in checks
            if step>=5: assert checks.get("action_norm",0)>0
            m.eval()
            dev=None
            if step%25==0:
                valstart=clock()
                val=validation(splits["validation"],gen)
                dev=dict(**summary(val),elapsed=clock()-valstart,step=step)
                replace(out/f"dev-{step:03d}.json",dict(info=dev,rows=val))
                assert dev["invalid"]<len(val)
                print("dev",dev,flush=True)
                if best is None or (dev["ok"],-dev["calls"])>(best["ok"],-best["calls"]):
                    best=dev
            save(out,step,p,m,opt,h,gen,dev,best,checks)
    print("finished",arm,end,real.now())

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("name",choices=("A","B","pilot"))
    a.add_argument("--stop",type=int)
    a.add_argument("--resume",action="store_true")
    run(a.parse_args())
