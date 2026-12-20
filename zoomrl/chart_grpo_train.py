"""GRPO from the SFT LoRA. Default behavior checks gradients without an optimizer step."""
import argparse,copy,math,time
from pathlib import Path
from .chart_grpo import (BASE,OUT,BA,G,ADAPTER,LR,CLIP,SEEDS,check_start,spec,dataset,groups,
            build,encode,sampler,sample,score,metrics,prepare,close,verify,real,replace,file_sha,load)
from .chart_open import replay_open,generate_open
from .sft_baseline import tasks as dev_tasks,run as dev_run,BATCH as DEV_BATCH
from .chart_eval import report

POLICY=OUT/"policy"

def config():
    return dict(sample=spec(),code=file_sha(Path(__file__)),lr=LR,clip=CLIP,epochs_per_batch=1,
                objective="GRPO: sum tokenwise clipped surrogate per episode / generated length; mean over full batch",
                optimizer="AdamW no decay, global norm 1",reference_kl=0)

def check_rows(chunk,images,rows):
    assert len(rows)==len(chunk)*G
    replay=copy.deepcopy(rows)
    score(replay)
    assert rows==replay
    for t,pair,g in zip(chunk,images,groups(rows)):
        for r in g:
            verify(t,r,pair,True,"box")
            for turn in r["turns"]:
                assert len(turn["old_logp"])==turn["generated"]
                assert all(math.isfinite(z) and z<=0 for z in turn["old_logp"])

def policy_loss(logp,old,adv,clip=CLIP):
    import torch
    ratio=(logp-old).exp()
    return -torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv),ratio

def per_turn(p,m,h,t,r,total):
    import torch
    b=encode(p,[h],"box")
    n=b["input_ids"].shape[-1]
    assert n==t["input_tokens"] and int((b["input_ids"]==m.config.image_token_id).sum())==t["visual"]
    ids=torch.tensor([t["token_ids"]])
    length=ids.shape[1]
    assert length==t["generated"]==len(t["old_logp"])
    text_ids=t["token_ids"][:-1] if t["eos"] else t["token_ids"]
    assert p.tokenizer.decode(text_ids,skip_special_tokens=False)==t["text"]
    # Supervise only actually sampled assistant tokens, including call syntax and EOS.
    b["input_ids"]=torch.cat((b["input_ids"],ids),dim=1)
    for key,v in (("attention_mask",1),("mm_token_type_ids",0)):
        if key in b:b[key]=torch.cat((b[key],b[key].new_full((1,length),v)),dim=1)
    logits=m(**b.to("cuda"),use_cache=False,logits_to_keep=length+1).logits[0,:-1].float()
    assert logits.shape[0]==length
    lp=logits.log_softmax(-1).gather(1,ids.to("cuda").T).flatten()
    old=lp.new_tensor(t["old_logp"])
    terms,ratio=policy_loss(lp,old,r["adv"])
    loss=terms.sum()/(total*r["length"])
    assert torch.isfinite(loss) and torch.isfinite(ratio).all()
    loss.backward()
    with torch.no_grad():
        return float(loss),length,float((lp-old).abs().sum()),int(((ratio-1).abs()>CLIP).sum())

def gradient(p,m,chunk,images,rows,params):
    import torch
    check_rows(chunk,images,rows)
    m.train()
    m.zero_grad(set_to_none=True)
    total=0.;delta=0.;clipped=0;count=0;used=0
    for t,pair,g in zip(chunk,images,groups(rows)):
        for r in g:
            if not r["adv"]:continue
            n=0
            for h,turn in replay_open(t,pair,r):
                loss,k,d,c=per_turn(p,m,h,turn,r,len(rows))
                n+=k;total+=loss;delta+=d;clipped+=c
            assert n==r["length"]
            count+=n;used+=1
    norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    assert bool(used)==bool(norm) and math.isfinite(norm)
    return dict(active_trajectories=used,loss=total,grad_norm=norm,supervised_tokens=count,
             mean_abs_logp_diff=delta/max(count,1),outside_clip=clipped,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))

def init(adapter):
    p,m=build(adapter,True)
    named=[(k,v) for k,v in m.named_parameters() if v.requires_grad]
    assert all("language_model.layers." in k and ".lora_" in k for k,_ in named)
    assert sum(v.numel() for _,v in named)==11796480
    return p,m,[v for _,v in named]

def check():
    """Consume one pilot batch for autograd only. No optimizer and no saved updates."""
    import torch
    items=dataset("pilot")
    folder=OUT/"pilot"
    lock=folder/"protocol.json"
    assert load(lock)["spec"]==spec()
    for i in range(0,len(items),BA):
        doc=load(folder/f"sample-{i//BA:03d}.json")
        assert doc["key"]==file_sha(lock) and doc["seed"]==SEEDS["pilot"]+i//BA
        if metrics(doc["rows"])["mixed"]>0:break
    else:raise ValueError("No mixed pilot groups; inspect sampling before training.")
    chunk=items[i:i+BA]
    images=[prepare(t) for t in chunk]
    p,m,params=init(BASE)
    torch.manual_seed(SEEDS["pilot"]+i//BA)
    before=[v.detach().clone() for v in params]
    try:
        measured=gradient(p,m,chunk,images,doc["rows"],params)
        assert all(torch.equal(a,b) for a,b in zip(before,params))
        assert all(v.grad is None for v in m.parameters() if not v.requires_grad)
        assert measured["supervised_tokens"]>0
        m.zero_grad(set_to_none=True)
    finally:close(images)
    check_start()
    result=dict(batch=i//BA,weights=ADAPTER,optimizer_steps=0,unchanged=True,**measured,
                at=real.now(),config=config())
    replace(OUT/"preflight.json",result)
    print("PREFLIGHT",measured,"verified unchanged",real.now(),flush=True)

def checkpoint(m,opt,step,tag):
    import torch
    folder=POLICY/f"s{step:04d}"
    folder.mkdir(exist_ok=True)
    m.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
    last=POLICY/"last.json"
    slot="optim1.pt" if last.exists() and load(last)["optimizer"]=="optim0.pt" else "optim0.pt"
    tmp=POLICY/"optimizer.part"
    torch.save({"step":step,"state":opt.state_dict()},tmp)
    tmp.replace(POLICY/slot)
    meta=dict(step=step,protocol=tag,adapter=folder.name,hash=file_sha(folder/"adapter_model.safetensors"),
              config=file_sha(folder/"adapter_config.json"),optimizer=slot,opt_hash=file_sha(POLICY/slot),at=real.now())
    replace(folder/"step.json",meta)
    replace(last,meta)
    print("CHECKPOINT",step,meta["hash"],flush=True)

def restore(meta,tag):
    folder=POLICY/meta["adapter"]
    assert meta["protocol"]==tag and load(folder/"step.json")==meta
    assert file_sha(folder/"adapter_model.safetensors")==meta["hash"]
    assert file_sha(folder/"adapter_config.json")==meta["config"]
    return folder

def train(until):
    """Explicit opt-in. New trajectories on every batch, never train on cached pilot data."""
    import torch
    items=dataset("train")
    assert 0<until<=len(items)//BA
    path=POLICY/"protocol.json"
    POLICY.mkdir(exist_ok=True)
    cfg=config()
    if path.exists():assert load(path)["config"]==cfg
    else:replace(path,dict(config=cfg,start=real.now()))
    tag=file_sha(path)
    last=POLICY/"last.json"
    prior=load(last) if last.exists() else None
    start=prior["step"] if prior else 0
    if start>=until:return
    adapter=restore(prior,tag) if prior else BASE
    p,m,params=init(adapter)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    if prior:
        slot=POLICY/prior["optimizer"]
        assert file_sha(slot)==prior["opt_hash"]
        state=torch.load(slot,map_location="cpu",weights_only=True)
        assert state["step"]==start
        opt.load_state_dict(state["state"])
    gen=sampler(p,m)
    for step in range(start+1,until+1):
        tic=time.monotonic()
        chunk=items[BA*(step-1):BA*step]
        images=[prepare(t) for t in chunk]
        seed=SEEDS["train"]+step
        try:
            m.eval()
            rows=sample(chunk,images,gen,seed)
            # Use the serialized representation for the same checks as offline replay.
            import json
            rows=json.loads(json.dumps(rows,allow_nan=False))
            info=gradient(p,m,chunk,images,rows,params)
            if info["active_trajectories"]:opt.step()
            opt.zero_grad(set_to_none=True)
        finally:close(images)
        record=dict(protocol=tag,step=step,seed=seed,rows=rows,stats=metrics(rows),grad=info,
                    seconds=time.monotonic()-tic,at=real.now())
        replace(POLICY/f"batch-{step:04d}.json",record)
        print("TRAIN",step,record["stats"]["ok"],record["stats"]["mixed"],info["grad_norm"],real.now(),flush=True)
        if step%25==0 or step==until:checkpoint(m,opt,step,tag)
    check_start()

def evaluate(step):
    import torch
    path=POLICY/"protocol.json"
    assert load(path)["config"]==config()
    folder=POLICY/f"s{step:04d}"
    meta=load(folder/"step.json")
    assert restore(meta,file_sha(path))==folder
    p,m=build(folder)
    gen=generate_open(p,m)
    tasks=dev_tasks()
    for mode in ("greedy","preview"):
        rows=[]
        for i in range(0,len(tasks),DEV_BATCH):
            torch.manual_seed(402000+i)
            rows+=dev_run(tasks[i:i+DEV_BATCH],mode,gen,p.tokenizer)
        assert len(rows)==888
        replace(folder/(mode+".json"),dict(step=step,adapter=meta["hash"],rows=rows,summary=report(rows)))
        print("DEV",step,mode,report(rows),flush=True)

if __name__=="__main__":
    assert __debug__
    ap=argparse.ArgumentParser()
    action=ap.add_mutually_exclusive_group()
    action.add_argument("--train-until",type=int)
    action.add_argument("--eval-step",type=int)
    args=ap.parse_args()
    if args.train_until is not None:train(args.train_until)
    elif args.eval_step is not None:evaluate(args.eval_step)
    else:check()
