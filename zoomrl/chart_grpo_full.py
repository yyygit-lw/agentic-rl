"""A full pass over the 3,176 non-pilot prompts, with a small per-zoom cost."""
import argparse,copy,fcntl,json,math,statistics,time
from datetime import datetime,timedelta
from pathlib import Path
from . import chart_grpo_train as core
from .chart_grpo import (
    ADAPTER,BASE,OUT,BA,G,CLIP,LR,SEEDS,build,check_start,close,dataset,file_sha,groups,
    load,metrics,prepare,real,replace,sample,sampler,score,verify)
from .chart_open import generate_open,replay_open
from .chart_eval import report
from .sft_baseline import BATCH as EVAL_BATCH,run as dev_run,tasks as dev_tasks

POLICY=core.POLICY
COST=.01
FLOOR=.5
EPS=1e-4
END=397

def priced(rows):
    """Center rewards within each question, protecting tiny cost differences from amplification."""
    assert len(rows)%G==0
    for g in groups(rows):
        assert len({r["id"] for r in g})==1 and [r["draw"] for r in g]==list(range(G))
        for r in g:
            valid=r["reason"]=="answer"
            assert valid or not r["correct"]
            r["task_reward"]=float(r["correct"]) if valid else -.25
            r["fee"]=COST*len(r["calls"])
            r["reward"]=r["task_reward"]-r["fee"]
        rewards=[r["reward"] for r in g]
        mu=statistics.mean(rewards)
        sd=statistics.stdev(rewards)
        den=max(FLOOR,sd)+EPS
        for r in g:
            r.update(mean=mu,std=sd,denominator=den,adv=(r["reward"]-mu)/den,
                     length=sum(t["generated"] for t in r["turns"]))
        assert abs(sum(r["adv"] for r in g))<1e-8

def pricing_audit():
    paths=sorted((OUT/"pilot").glob("sample-*.json"))
    rows=[r for f in paths for r in load(f)["rows"]]
    assert len(rows)==512
    old=copy.deepcopy(rows)
    score(old)
    assert rows==old
    priced(rows)
    cost_only=[];sign_changes=0;unchanged=0
    for g,ref in zip(groups(rows),groups(old)):
        if not g[0]["std"]:unchanged+=1
        if not ref[0]["std"] and g[0]["std"]:cost_only.append(g)
        if ref[0]["std"]:
            sign_changes+=sum(r["adv"]*b["adv"]<=0 for r,b in zip(g,ref) if b["adv"])
    def maximum(floor):
        return max(abs((r["reward"]-r["mean"])/(max(r["std"],floor)+EPS))
                   for g in cost_only for r in g)
    return dict(pilot_questions=len(rows)//G,baseline_active=metrics(old)["active"],
        active=metrics(rows)["active"],cost_only_groups=len(cost_only),zero_signal=unchanged,
        cost_only_plain_max=maximum(0),cost_only_guarded_max=maximum(FLOOR),sign_changes=sign_changes)

def plan():
    cfg=core.config()
    cfg["sample"]["reward"]="valid: exact=1 wrong=0; invalid=-0.25; subtract 0.01 per executed zoom in all cases"
    cfg["sample"]["advantage"]="center by question; divide by max(sample standard deviation,0.5)+0.0001"
    return dict(**cfg,runner=file_sha(Path(__file__)),cost=COST,floor=FLOOR,eps=EPS,
                end=END,initial=ADAPTER,evaluation="final dev only, greedy and preview, 888 questions")

def optimize(p,m,items,images,rows,params,opt):
    import torch
    # Replay the original sampling and classification checks before replacing zero-cost scores.
    core.check_rows(items,images,rows)
    priced(rows)
    m.train()
    opt.zero_grad(set_to_none=True)
    loss=0.;delta=0.;clipped=0;tokens=0;active=0
    for t,pair,g in zip(items,images,groups(rows)):
        for r in g:
            if not r["adv"]:continue
            n=0
            for h,turn in replay_open(t,pair,r):
                value,k,d,c=core.per_turn(p,m,h,turn,r,len(rows))
                loss+=value;n+=k;delta+=d;clipped+=c
            assert n==r["length"]
            tokens+=n;active+=1
    norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
    assert math.isfinite(norm) and bool(norm)==bool(active)
    if active:opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return dict(active_trajectories=active,updated=bool(active),loss=loss,grad_norm=norm,
         supervised_tokens=tokens,mean_abs_logp_diff=delta/max(tokens,1),outside_clip=clipped,
         peak_mib=round(torch.cuda.max_memory_allocated()/2**20))

def policy_stats(rows):
    return dict(**metrics(rows),mean_reward=statistics.mean(r["reward"] for r in rows),
                fee_only=sum(not any(r["task_reward"]!=g[0]["task_reward"] for r in g) and
                             g[0]["std"]>0 for g in groups(rows)),
                mean_calls=sum(len(r["calls"]) for r in rows)/len(rows))

def train():
    import torch
    assert __debug__
    items=dataset("train")
    assert len(items)==END*BA and len({t["source"] for t in items})==len(items)
    assert not {t["source"] for t in dataset("pilot")}&{t["source"] for t in items}
    assert load(OUT/"preflight.json")["weights"]==ADAPTER
    path=POLICY/"protocol.json"
    cfg=plan()
    if path.exists():assert load(path)["config"]==cfg
    else:replace(path,dict(config=cfg,start=real.now(),pilot=pricing_audit(),gpu=torch.cuda.get_device_name(0)))
    tag=file_sha(path)
    last=POLICY/"last.json"
    prior=load(last) if last.exists() else None
    start=prior["step"] if prior else 0
    print("PLAN",start,END,tag,real.now(),flush=True)
    if start==END:
        core.restore(prior,tag)
        return
    adapter=core.restore(prior,tag) if prior else BASE
    p,m,params=core.init(adapter)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    if prior:
        slot=POLICY/prior["optimizer"]
        assert file_sha(slot)==prior["opt_hash"]
        state=torch.load(slot,map_location="cpu",weights_only=True)
        assert state["step"]==start
        opt.load_state_dict(state["state"])
        del state
    gen=sampler(p,m)
    began=time.monotonic()
    print("READY",real.now(),flush=True)
    for step in range(start+1,END+1):
        tic=time.monotonic()
        chunk=items[BA*(step-1):BA*step]
        images=[prepare(t) for t in chunk]
        seed=SEEDS["train"]+step
        try:
            m.eval()
            rows=sample(chunk,images,gen,seed)
            rows=json.loads(json.dumps(rows,allow_nan=False))
            sampled=time.monotonic()
            info=optimize(p,m,chunk,images,rows,params,opt)
        finally:close(images)
        stats=policy_stats(rows)
        rec=dict(protocol=tag,step=step,seed=seed,rows=rows,stats=stats,grad=info,
                 sample_seconds=sampled-tic,seconds=time.monotonic()-tic,at=real.now())
        replace(POLICY/f"batch-{step:04d}.json",rec)
        if step in (1,END) or step%25==0:core.checkpoint(m,opt,step,tag)
        elapsed=time.monotonic()-began
        rate=elapsed/(step-start)
        eta=(datetime.now().astimezone()+timedelta(seconds=rate*(END-step))).isoformat(timespec="seconds")
        progress=dict(step=step,total=END,questions=BA*step,draws=BA*step*G,
                      last_step_s=rec["seconds"],mean_step_s=rate,train_eta=eta,at=real.now())
        replace(POLICY/"progress.json",progress)
        print("TRAIN",step,stats["ok"],stats["mixed"],stats["fee_only"],stats["total"],
              "norm",round(info["grad_norm"],4),"seconds",round(rec["seconds"],2),
              "mean",round(rate,2),"eta",eta,real.now(),flush=True)
    check_start()
    print("TRAIN_COMPLETE",real.now(),flush=True)

def audit():
    """Recompute every reward, credit, and batch statistic before evaluating."""
    items=dataset("train")
    path=POLICY/"protocol.json"
    assert load(path)["config"]==plan()
    tag=file_sha(path)
    meta=load(POLICY/"last.json")
    assert meta["step"]==END and file_sha(POLICY/meta["optimizer"])==meta["opt_hash"]
    folder=core.restore(meta,tag)
    updates=0;seen=set();summary=[]
    for step in range(1,END+1):
        doc=load(POLICY/f"batch-{step:04d}.json")
        assert doc["protocol"]==tag and doc["step"]==step and doc["seed"]==SEEDS["train"]+step
        rows=doc["rows"]
        assert len(rows)==BA*G
        copy_rows=copy.deepcopy(rows)
        priced(copy_rows)
        assert copy_rows==rows and doc["stats"]==policy_stats(rows)
        assert doc["grad"]["supervised_tokens"]==sum(r["length"] for r in rows if r["adv"])
        assert doc["grad"]["updated"]==bool(doc["stats"]["active"])
        updates+=int(doc["grad"]["updated"])
        for t,g in zip(items[BA*(step-1):BA*step],groups(rows)):
            assert t["sample_id"] not in seen
            seen.add(t["sample_id"])
            pair=prepare(t)
            for r in g:verify(t,r,pair,True,"box")
            close([pair])
        summary.append(dict(step=step,seconds=doc["seconds"],**doc["stats"],**doc["grad"]))
    assert len(seen)==len(items)
    replace(POLICY/"audit.json",dict(adapter=meta["hash"],questions=len(seen),
            draws=len(seen)*G,updates=updates,stats=summary))
    print("AUDIT_COMPLETE",len(seen),updates,real.now(),flush=True)
    return folder,meta

def evaluate():
    import torch
    from .sft_base_report import cluster_pair
    folder,meta=audit()
    p,m=build(folder)
    gen=generate_open(p,m)
    questions=dev_tasks()
    assert len(questions)==888
    scores={}
    for mode in ("greedy","preview"):
        rows=[]
        parts=folder/("eval-"+mode)
        parts.mkdir(exist_ok=True)
        for i in range(0,len(questions),EVAL_BATCH):
            chunk=questions[i:i+EVAL_BATCH]
            torch.manual_seed(402000+i)
            dest=parts/f"{i:04d}.json"
            if not dest.exists():
                replace(dest,dict(adapter=meta["hash"],rows=dev_run(chunk,mode,gen,p.tokenizer)))
            saved=load(dest)
            assert saved["adapter"]==meta["hash"] and len(saved["rows"])==len(chunk)
            for t,r in zip(chunk,saved["rows"]):
                pair=prepare(t)
                verify(t,r,pair,True,mode)
                close([pair])
            rows+=saved["rows"]
            if len(rows)%120==0:print("DEV",mode,len(rows),real.now(),flush=True)
        base=load(BASE.parent/"eval"/(mode+".json"))
        assert base["key"]["adapter"]==ADAPTER and [r["id"] for r in rows]==[r["id"] for r in base["rows"]]
        paired=[dict(q=t,grpo=r,sft=b) for t,r,b in zip(questions,rows,base["rows"])]
        scores[mode]=dict(grpo=report(rows),sft=report(base["rows"]),paired=cluster_pair(paired,"grpo","sft"))
        replace(folder/(mode+".json"),dict(step=END,adapter=meta["hash"],rows=rows,summary=report(rows)))
        print("SCORES",mode,scores[mode],real.now(),flush=True)
    replace(POLICY/"results.json",dict(adapter=meta["hash"],scores=scores,at=real.now()))
    print("EVAL_COMPLETE",real.now(),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("pricing","train","evaluate"))
    args=parser.parse_args()
    assert __debug__
    if args.action=="pricing":print(pricing_audit())
    else:
        POLICY.mkdir(exist_ok=True)
        with (POLICY/"job.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.action=="train":train()
            else:evaluate()
