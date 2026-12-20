"""Train-only rollouts for the SFT adapter, with exact per-token sampling log probabilities."""
import math
from pathlib import Path
from .chart_grpo_data import OUT,BA,PILOT,file_sha,load,read,real
from .sft_baseline import prepare,setting
from .chart_open import rollout,image_count,G,LIMIT
from .rl_core import build,encode,replace
from .rl2 import credit
from .chart_eval import report
from .chart_report import verify

BASE=Path("runs/sft-v1/s0966")
ADAPTER="4bc5c35e0b2ad0259e04e61c00740af6e252eb9bf263d5ab4e047ffc0fd3d062"
DATA="981175ebafcad9c6d9e522df179de63747fb5bcc7d2442fd480f839e4f970419"
SAMPLE=dict(do_sample=True,temperature=1.,top_p=1.,top_k=0)
SEEDS={"pilot":610000,"train":710000}
LR=2.e-6
CLIP=.2

def check_start():
    assert __debug__ and G==4 and LIMIT==128
    assert file_sha(BASE/"adapter_model.safetensors")==ADAPTER==load(BASE/"step.json")["hash"]
    assert file_sha(BASE/"adapter_config.json")==load(BASE/"step.json")["config"]
    assert file_sha(OUT/"data.jsonl")==DATA
    info,=read(OUT/"data.jsonl")
    assert info["code"]==file_sha(Path("zoomrl/chart_grpo_data.py"))
    assert file_sha(OUT/"pilot.jsonl")==info["pilot"]["sha"]
    assert file_sha(OUT/"train.jsonl")==info["train"]["sha"]
    assert info["pilot"]["n"]==PILOT and info["train"]["n"]%BA==0
    return info

def spec():
    check_start()
    return dict(adapter=ADAPTER,data=DATA,environment=setting(),sampler=SAMPLE,
                group=G,prompts=BA,budget=LIMIT,seeds=SEEDS,
                reward="exact=1 wrong=0 malformed=-0.25 no fee no location bonus",
                advantage="sample stdev + 1e-4, normalized within question",
                code={k:file_sha(Path("zoomrl")/(k+".py")) for k in
                      ("chart_grpo","chart_grpo_data","rl2","rollout","chart_report")})

def dataset(name):
    assert name in SEEDS
    info=check_start()
    items=read(OUT/(name+".jsonl"))
    assert len(items)==info[name]["n"]
    return items

def sampler(p,m):
    import torch
    from transformers import GenerationConfig
    end=m.generation_config.eos_token_id
    end=end if isinstance(end,list) else [end]
    pad=m.generation_config.pad_token_id
    @torch.inference_mode()
    def generate(histories,mode,limits):
        assert mode=="box" and len(histories)==len(limits) and not m.training
        b=encode(p,histories,mode)
        assert b["attention_mask"][:,-1].all()
        assert len(b["image_grid_thw"])==sum(image_count(h) for h in histories)
        lengths=b["attention_mask"].sum(1).tolist()
        visual=(b["input_ids"]==m.config.image_token_id).sum(1).tolist()
        cfg=GenerationConfig(**SAMPLE,num_beams=1,use_cache=True,return_dict_in_generate=True,
              output_scores=True,max_new_tokens=max(limits),eos_token_id=end,pad_token_id=pad)
        start=b["input_ids"].shape[1]
        result=m.generate(**b.to("cuda:0"),generation_config=cfg)
        tokens=result.sequences[:,start:]
        assert len(result.scores)==tokens.shape[1]
        lp=torch.stack([v.float().log_softmax(-1).gather(1,tokens[:,j:j+1]).squeeze(1)
                         for j,v in enumerate(result.scores)],dim=1).cpu().tolist()
        turns=[]
        for j,seq in enumerate(tokens.tolist()):
            seq=seq[:limits[j]]
            k=next((i for i,x in enumerate(seq) if x in end),None)
            if k is not None:seq=seq[:k+1]
            logp=lp[j][:len(seq)]
            assert all(math.isfinite(x) and x<=0 for x in logp)
            text=p.tokenizer.decode(seq if k is None else seq[:-1],skip_special_tokens=False)
            turns.append(dict(text=text,input_tokens=lengths[j],visual=visual[j],generated=len(seq),
                    eos=k is not None,token_ids=seq,old_logp=logp))
        return turns
    return generate

def score(rows):
    # No calls, box locations, names or demonstration lengths enter the reward.
    credit(rows,"A")
    for r in rows:
        expected=float(r["correct"]) if r["reason"]=="answer" else -.25
        assert r["reward"]==expected

def groups(rows):
    assert len(rows)%G==0
    return [rows[i:i+G] for i in range(0,len(rows),G)]

def metrics(rows):
    gs=groups(rows)
    totals=[sum(r["correct"] for r in g) for g in gs]
    return dict(**report(rows),questions=len(gs),all_correct=totals.count(G),all_wrong=totals.count(0),
        mixed=sum(0<n<G for n in totals),active=sum(g[0]["std"]>0 for g in gs),
        distinct_paths=sum(len({tuple(tuple(c["rect"]) for c in r["calls"]) for r in g})>1 for g in gs),
        distinct_counts=sum(len({len(r["calls"]) for r in g})>1 for g in gs))

def sample(chunk,images,generate,seed):
    import torch
    torch.manual_seed(seed)
    # Scoring fields are used after rollout only. No box or evidence record in the jobs.
    prompts=[dict(sample_id=t["sample_id"],question=t["question"],group="digits",answer="__unused__")
             for t in chunk]
    rows=rollout(prompts,images,"box",generate)
    assert len(rows)==len(chunk)*G
    for t,g in zip(chunk,groups(rows)):
        for r in g:
            assert t["sample_id"]==r["id"] and not r["correct"]
            r["correct"]=r["reason"]=="answer" and r["pred"]==t["answer"]
    score(rows)
    return rows

def close(images):
    for pair in images:
        for im in pair:im.close()

def pilot():
    import torch,transformers
    items=dataset("pilot")
    path=OUT/"pilot"
    path.mkdir(exist_ok=True)
    lock=path/"protocol.json"
    plan=spec()
    if lock.exists():assert load(lock)["spec"]==plan
    else:replace(lock,dict(spec=plan,start=real.now(),torch=torch.__version__,
                       transformers=transformers.__version__,gpu=torch.cuda.get_device_name()))
    key=file_sha(lock)
    p,m=build(BASE)
    generate=sampler(p,m)
    assert not any(x.requires_grad for x in m.parameters())
    cumulative=[]
    print("READY",ADAPTER,real.now(),flush=True)
    for i in range(0,len(items),BA):
        chunk=items[i:i+BA]
        images=[prepare(t) for t in chunk]
        seed=SEEDS["pilot"]+i//BA
        f=path/f"sample-{i//BA:03d}.json"
        try:
            if not f.exists():
                rows=sample(chunk,images,generate,seed)
                replace(f,dict(key=key,seed=seed,rows=rows,summary=metrics(rows),at=real.now()))
            doc=load(f)
            assert doc["key"]==key and doc["seed"]==seed and doc["summary"]==metrics(doc["rows"])
            for t,pair,g in zip(chunk,images,groups(doc["rows"])):
                for r in g:verify(t,r,pair,True,"box")
            cumulative.extend(doc["rows"])
        finally:close(images)
        s=metrics(cumulative)
        print("PILOT",s["questions"],"ok",s["ok"],"mixed",s["mixed"],
              "active",s["active"],"invalid",s["invalid"],real.now(),flush=True)
    check_start()
    print("PILOT_DONE",s,real.now(),flush=True)

if __name__=="__main__":pilot()
