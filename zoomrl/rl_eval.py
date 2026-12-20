"""Frozen one-image paired benchmark. All control flow uses only image geometry or calls."""
import argparse,json,os,statistics,time
from pathlib import Path
from . import real
from .vp_data import sha,read,ROOT,canonical
from .vp_full import data,scripts,play_batch,prepare,act,start,visual_tokens,LIMIT
from .rl_core import build,generator,replace,encode,summary,fingerprint
from .rl_gate import verify,BASE,get

DEST=BASE/"evaluation"
MODES={"base":["preview","free"],"A":["free"],"B":["free","preview","forced","oracle","wrong","high"]}
PREFIX='<tool_call>\n{"name": "zoom", "arguments": {"bbox_2d": ['
SUFFIX=']}}\n</tool_call>'
OOD=ROOT/"ood-v1.jsonl"

def subsets():
    sets=data()
    ood=read(OOD)
    assert len(ood)==120
    allrows=[r for rows in list(sets.values())+[ood] for r in rows]
    assert len({r["sha256"] for r in allrows})==len({r["sample_id"] for r in allrows})==2170
    sig=[int(t["dhash"],16) for rows in sets.values() for t in rows]
    for t in ood:
        h=int(t["dhash"],16)
        assert min((h^s).bit_count() for s in sig)>5
        sig.append(h)
    return dict(test=sets["test"],ood=ood)

def plan():
    runs={}
    for name in ("A","B"):
        steps,state=verify(name)
        assert state["step"]==200
        runs[name]=dict(weights=state["hash"],checkpoint=state["adapter"],initial=state["checks"]["init"],
                        settings=fingerprint(BASE/name/"config.json"))
    assert runs["A"]["initial"]==runs["B"]["initial"]
    subsets()
    return dict(revision=real.REVISION,modes=MODES,runs=runs,decoding="greedy",batch=1,
        hashes={**scripts(),**{s:fingerprint(Path("zoomrl",s+".py")) for s in
            ("rl_data","rl_train","rl_core","rl_eval","rl_gate","rl_metrics","environment")}},
        data={n:fingerprint(ROOT/(n+".jsonl")) for n in ["train","validation","test","ood-v1","course-v1"]},
        side=384,ood_side=288,ood_modes=["free"],limit=LIMIT,random_seeds=1000,bootstrap=3000,
        primary=["B.free-base.free","B.free-A.free","B.free-B.random","B.oracle-B.wrong"],
        match="nearest mean processed visual tokens of B.free over multiples of 32, 384..1024",
        marked_threshold=.5,primary_metric="canonical exact",steps=200)

def freeze():
    DEST.mkdir(exist_ok=True,parents=True)
    spec=plan()
    f=DEST/"freeze.json"
    if f.exists():
        assert get(f)["spec"]==spec
    else:
        replace(f,dict(at=real.now(),spec=spec))
    print("locked",fingerprint(f),get(f)["at"])
    return spec

def grammar(s):
    """All legal next characters for a comma-separated integer box, no gold inputs."""
    parts=s.split(", ")
    vals=[int(v) for v in parts[:-1]]
    idx=len(vals)
    assert idx<=3
    lo=0 if idx<2 else vals[idx-2]+1
    hi=999 if idx<2 else 1000
    options=[str(i) for i in range(lo,hi+1)]
    tail=parts[-1]
    allowed={q[len(tail)] for q in options if q.startswith(tail) and len(q)>len(tail)}
    if tail in options:
        allowed.add("," if idx<3 else "]")
    assert allowed
    return allowed

def forced(p,m,h):
    """Constrained greedy decoding. The model chooses all coordinates, syntax is fixed."""
    import torch
    from transformers import GenerationConfig
    tok=p.tokenizer
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    b=encode(p,[h],"greedy")
    n=b["input_ids"].shape[1]
    visual=int((b["input_ids"]==m.config.image_token_id).sum())
    head,tail=enc(PREFIX),enc(SUFFIX)
    stops=m.generation_config.eos_token_id
    eos=stops[0] if isinstance(stops,list) else stops
    sep=enc(", ")
    assert len(sep)==2 and all(len(enc(c))==1 for c in "0123456789,]")
    def allowed(_,input_ids):
        ids=input_ids[n:].tolist()
        if len(ids)<len(head): return [head[len(ids)]]
        rest=ids[len(head):]
        if tail[0] in rest:
            k=len(rest)-rest.index(tail[0])
            return [tail[k] if k<len(tail) else eos]
        if rest and rest[-1]==sep[0]: return [sep[1]]
        return sorted(enc(c)[0] if c!="]" else tail[0] for c in grammar(tok.decode(rest)))
    cfg=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=LIMIT,use_cache=True,
                        pad_token_id=m.generation_config.pad_token_id,eos_token_id=eos)
    with torch.inference_mode():
        ids=m.generate(**b.to("cuda"),generation_config=cfg,prefix_allowed_tokens_fn=allowed)[0,n:].tolist()
    assert ids[-1]==eos
    return dict(text=tok.decode(ids[:-1],skip_special_tokens=False),input_tokens=n,visual=visual,
                generated=len(ids),token_ids=ids,eos=True,constrained=True)

def single(t,pair,mode,p,m,gen):
    full,view=pair
    if mode in ("preview","free","high","oracle"):
        kind={"free":"greedy","high":"preview","oracle":"box_ref"}.get(mode,mode)
        r=play_batch([t],[pair],kind,gen)[0]
    else:
        assert mode in ("forced","wrong")
        h=start(view,t["question"],"greedy")
        turns=[]
        left=LIMIT
        if mode=="forced":
            t1=forced(p,m,h)
            why,args=act(t1,True)
            assert why=="zoom"
            turns.append(t1)
            left-=t1["generated"]
        else:
            args=real.reference(t,"wrong_box")
        call=real.add_crop(h,full,"box",args)
        assert call and left>0
        call["coverage"]=real.coverage(call["rect"],t["bbox"]) if t["bbox"] else None
        turn=gen([h],"greedy",[left])[0]
        assert turn["visual"]==visual_tokens(*view.size)+visual_tokens(*call["size"])
        why,pred=act(turn,False)
        r=dict(id=t["sample_id"],group=t["group"],pred=pred,reason=why,call=call,
            correct=canonical(pred,t["group"])==canonical(t["answer"],t["group"]),
            turns=turns+[turn],preview_size=view.size)
    r["mode"]=mode
    return r

def grid(t,side):
    return [32*max(1,round(side*d/max(t["width"],t["height"])/32)) for d in (t["width"],t["height"])]

def match(tasks,rows):
    budget=summary(rows)["visual"]
    return min(range(384,1025,32),key=lambda s:abs(statistics.mean(visual_tokens(*grid(t,s)) for t in tasks)-budget))

def file_for(name,split,mode):
    return DEST/f"{name}-{split}-{mode}.json"

def open_model(name):
    return build(None if name=="base" else BASE/name/"s200")

def bench(name):
    import torch
    lock=fingerprint(DEST/"freeze.json")
    p,m=open_model(name)
    gen=generator(p,m)
    warm=data()["validation"][:3]
    img=[prepare(t) for t in warm]
    for split,tasks in subsets().items():
        modes=MODES[name] if split=="test" else ["free"]
        for mode in modes:
            dest=file_for(name,split,mode)
            if dest.exists():
                assert get(dest)["lock"]==lock
                continue
            side=288 if split=="ood" else 384
            if mode=="high":
                side=match(tasks,get(file_for("B","test","free"))["rows"])
            for t,pair in zip(warm,img):
                single(t,pair,mode if mode not in ("oracle","wrong") else "free",p,m,gen)
            torch.cuda.synchronize()
            begin=real.now()
            start_time=time.perf_counter()
            rows=[]
            cache=DEST/"progress"/dest.stem
            cache.mkdir(exist_ok=True,parents=True)
            for i,t in enumerate(tasks):
                if mode in ("oracle","wrong") and not t["bbox"]: continue
                f=cache/f"{i:04}.json"
                if f.exists():
                    saved=get(f)
                    assert saved["lock"]==lock and saved["row"]["id"]==t["sample_id"]
                    rows.append(saved["row"])
                    continue
                from .vp_calibrate import load_image
                full=load_image(t)
                torch.cuda.synchronize()
                tic=time.perf_counter()
                view=real.resize(full,side)
                r=single(t,(full,view),mode,p,m,gen)
                torch.cuda.synchronize()
                r.update(ms=1000*(time.perf_counter()-tic),split=split,model=name)
                rows.append(r)
                replace(f,dict(row=r,lock=lock))
                full.close()
                view.close()
                if len(rows)%50==0: print(name,split,mode,len(rows),real.now())
            info=dict(name=name,mode=mode,split=split,side=side,begin=begin,end=real.now(),
                      seconds=time.perf_counter()-start_time,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            replace(dest,dict(lock=lock,info=info,rows=rows))
            print("sealed",info,"n",len(rows),fingerprint(dest))
    del m,p,gen
    torch.cuda.empty_cache()

def smoke():
    p,m=build()
    gen=generator(p,m)
    tasks=[r for r in data()["train"] if r["bbox"]][:2]
    for t in tasks:
        pair=prepare(t)
        for mode in MODES["B"]:
            r=single(t,pair,mode,p,m,gen)
            print("smoke",mode,r["id"],r["reason"],(r["call"] or {}).get("args"))
    print("smoke ok")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--freeze-only",action="store_true")
    args=parser.parse_args()
    if args.smoke: smoke()
    else:
        freeze()
        if not args.freeze_only:
            for name in MODES: bench(name)
            print("complete",real.now())
