"""Paired dev checks. Replay constrained and disabled branches for each interior K."""
from pathlib import Path
from functools import lru_cache
import time,os,gc
from .rl2 import (BASE,PLAN,ARMS,SEEDS,END,lock,get,real,dataset,read,replace,
                  fingerprint,path,reused,summary)
from .rl_eval import PREFIX,SUFFIX,grammar,prepare,act,start,canonical,play_batch,LIMIT
from .rl_core import generator,build,encode
from .vp_full import visual_tokens

ROOT=BASE/"paired"
LOCK=ROOT/"lock.json"
BATCH=12

def decisions(arm,seed):
    root=path(arm,seed)
    rows=get(root/"dev-050.json")["rows"]
    assert len(rows)==150 and all(r["mode"]=="greedy" for r in rows)
    return sum(bool(r["call"]) for r in rows)

def spec():
    return dict(protocol=lock(),step=END,batch=BATCH,seeds=list(SEEDS),arms=list(ARMS),
          all_arms_dev="150, batch 12. K=0 or N is a degenerate control. Otherwise use both cached branches.",
          main="Raw dev free accuracy, calls, zero calls. Compare to random expected correctness for the same K.",
          trigger="On-policy call indicator applied to forced/disabled caches vs uniformly random K.",
          shifts="No tuning on test or OOD. Fixed follow-up on 300 internal test, both L and F for all three seeds. "
                 "When K is interior repeat the same matched analysis.",
          random=1000,paired=3000,
          files={k:fingerprint(Path("zoomrl",k+".py")) for k in
              ("rl2_eval","rl2_stats","rl_eval","rl_metrics")})

def seal():
    ROOT.mkdir(parents=True,exist_ok=True)
    now=spec()
    if LOCK.exists():assert get(LOCK)["spec"]==now
    else:replace(LOCK,dict(at=real.now(),spec=now))
    print("EVAL LOCK",fingerprint(LOCK),get(LOCK)["at"])

def tasks(split):
    if split=="validation":return dataset(split)
    from .vp_full import data
    assert split=="test"
    return data()["test"]

def forced_group(p,m,images,batch,gen):
    import torch
    from transformers import GenerationConfig
    hs=[start(view,t["question"],"greedy") for (_,view),t in zip(images,batch)]
    b=encode(p,hs,"greedy")
    n=b["input_ids"].shape[1]
    vis=(b["input_ids"]==m.config.image_token_id).sum(1).tolist()
    inp=b["attention_mask"].sum(1).tolist()
    tok=p.tokenizer
    def enc(s):return tok.encode(s,add_special_tokens=False)
    head,tail=enc(PREFIX),enc(SUFFIX)
    stops=m.generation_config.eos_token_id
    eos=stops[0] if isinstance(stops,list) else stops
    sep=enc(", ")
    assert len(sep)==2 and all(len(enc(c))==1 for c in "0123456789,]")
    @lru_cache(maxsize=1024)
    def choices(ids):
        if len(ids)<len(head):return [head[len(ids)]]
        rest=ids[len(head):]
        if tail[0] in rest:
            k=len(rest)-rest.index(tail[0])
            return [tail[k] if k<len(tail) else eos]
        if rest and rest[-1]==sep[0]:return [sep[1]]
        return sorted(enc(c)[0] if c!="]" else tail[0] for c in grammar(tok.decode(list(rest))))
    def allowed(_,ids):return choices(tuple(ids[n:].tolist()))
    cfg=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=LIMIT,use_cache=True,
                         pad_token_id=m.generation_config.pad_token_id,eos_token_id=eos)
    with torch.inference_mode():
        generated=m.generate(**b.to("cuda"),generation_config=cfg,prefix_allowed_tokens_fn=allowed)[:,n:].tolist()
    first=[]
    calls=[]
    for j,seq in enumerate(generated):
        ids=seq[:seq.index(eos)+1]
        turn=dict(text=tok.decode(ids[:-1],skip_special_tokens=False),input_tokens=inp[j],visual=vis[j],
                  generated=len(ids),token_ids=ids,eos=True,constrained=True)
        why,args=act(turn,True)
        assert why=="zoom" and len(ids)<LIMIT
        full,view=images[j]
        assert vis[j]==visual_tokens(*view.size)
        c=real.add_crop(hs[j],full,"box",args)
        assert c
        bbox=batch[j]["bbox"]
        c["coverage"]=real.coverage(c["rect"],bbox) if bbox else None
        first.append(turn)
        calls.append(c)
    second=gen(hs,"greedy",[LIMIT-r["generated"] for r in first])
    out=[]
    for j,t in enumerate(batch):
        c=calls[j]
        r=second[j]
        assert r["visual"]==vis[j]+visual_tokens(*c["size"])
        reason,pred=act(r,False)
        out.append(dict(id=t["sample_id"],group=t["group"],pred=pred,reason=reason,
            correct=canonical(pred,t["group"])==canonical(t["answer"],t["group"]),
            mode="forced",call=c,turns=[first[j],r],preview_size=images[j][1].size))
    return out

def run_batches(p,m,gen,tasks,modes):
    out={mode:[] for mode in modes}
    for i in range(0,len(tasks),BATCH):
        part=tasks[i:i+BATCH]
        imgs=[prepare(t) for t in part]
        for mode in modes:
            if mode=="forced":rows=forced_group(p,m,imgs,part,gen)
            else:rows=play_batch(part,imgs,mode,gen)
            assert [r["id"] for r in rows]==[t["sample_id"] for t in part]
            out[mode].extend(rows)
        for f,v in imgs:
            f.close()
            v.close()
    return out

def target(arm,seed,split):
    return ROOT/f"{split}-{arm}-{seed}.json"

def specs():
    for seed in SEEDS:
        for arm in ARMS:
            yield arm,seed,"validation"
            if arm in ("L","F"):yield arm,seed,"test"

def evaluate(arm,seed,split,memo):
    root=path(arm,seed)
    folder=root/"s050"
    devfile=root/"dev-050.json"
    checkpoint=get(folder/"step.json")["hash"]
    assert fingerprint(folder/"adapter_model.safetensors")==checkpoint
    assert get(folder/"step.json")["dev"]==get(devfile)["info"]
    dest=target(arm,seed,split)
    key=dict(lock=fingerprint(LOCK),arm=arm,seed=seed,step=END,weights=checkpoint,split=split,
             dev_hash=fingerprint(devfile))
    if dest.exists():
        assert get(dest)["key"]==key
        return
    begin=real.now()
    items=tasks(split)
    if split=="validation":
        free=get(devfile)["rows"]
    else:free=None
    if free is None or 0<sum(bool(r["call"]) for r in free)<len(items):
        if memo.get("ck")!=checkpoint:
            import torch
            memo.clear()
            gc.collect()
            torch.cuda.empty_cache()
            p,m=build(folder)
            memo.update(ck=checkpoint,p=p,m=m,gen=generator(p,m))
        args=memo["p"],memo["m"],memo["gen"],items
        if free is None:free=run_batches(*args,["greedy"])["greedy"]
    K=sum(bool(r["call"]) for r in free)
    branches=dict(free=free)
    if 0<K<len(items):
        branches.update(run_batches(*args,["preview","forced"]))
    replace(dest,dict(key=key,begin=begin,end=real.now(),n=len(items),K=K,rows=branches))
    print("EVAL",split,arm,seed,"K",K,"at",real.now(),flush=True)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    seal()
    if args.smoke:
        p,m=build()
        a=run_batches(p,m,generator(p,m),dataset("train")[:12],["preview","forced"])
        assert sum(bool(r["call"]) for r in a["forced"])==12
        print("smoke passed")
    elif not args.seal:
        memo={}
        for a,s,sp in specs():evaluate(a,s,sp,memo)
        print("EVALUATION FINISHED",real.now())
