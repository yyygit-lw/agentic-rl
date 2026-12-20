"""Train only on V2 native_train. Share prompt isolation and scoring with both validation panels."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import json
import math
import time

from PIL import Image
from .chart_eval import report
from .chart_open import rollout, generate_open, LIMIT, G, canonical
from .chart_report import verify
from .chart_grpo import sampler, groups, score, SAMPLE
from .chart_grpo_full import priced, optimize, policy_stats, COST, FLOOR, EPS, LR, CLIP
from .chart_grpo_train import init
from .mix_train import (OUT, SFT, STEPS, N, MANIFEST, ROOT, inputs, load, file_sha, read, save,
                        register, restore, restore_opt, progress, real, replace, build)
from .sft_io import view_path

POLICY=OUT/"grpo"
EVAL=OUT/"validation"
SIZES={"rl":5502,"dev":1252,"native_dev":467}
PANELS=("native_dev","dev")
BA=8
END=math.ceil(SIZES["rl"]/BA)
RL_SEED=810000
EVAL_BATCH=12

def tasks(split):
    if split not in SIZES:
        raise ValueError(split)
    gold="private/"+("native_train" if split=="rl" else split)
    inputs(split,gold,"sources")
    rows=read(ROOT/(split+".jsonl"))
    truth=read(ROOT/(gold+".jsonl"))
    keyed={q["id"]:q for q in truth}
    sources={s["source"]:s for s in read(ROOT/"sources.jsonl")}
    assert len(rows)==len(truth)==len(keyed)==len({r["sample_id"] for r in rows})==SIZES[split]
    out=[]
    for r in rows:
        assert set(r)=={"sample_id","preview","source","sha","question"}
        t=keyed[r["sample_id"]]
        item=sources[r["source"]]
        assert item["split"]==("train" if split=="rl" else "dev")
        assert item["sha256"]==r["sha"] and item["preview"]==r["preview"]
        assert t["source"]==r["source"] and t["question"]==r["question"]
        assert t["group"] in ("digits","count","color","word") and t["answer"]
        out.append(dict(**r,answer=t["answer"],group=t["group"],pair=t.get("pair"),op=t.get("op")))
    if split!="dev":
        assert len({r["source"] for r in out})==len(out)
    return out

@contextmanager
def views(batch):
    pairs=[]
    try:
        for t in batch:
            path=ROOT/"sources"/(t["source"]+".png")
            assert file_sha(path)==t["sha"]
            with Image.open(path) as im:
                full=im.convert("RGB")
            preview=real.resize(full,384)
            pairs.append((full,preview))
            assert view_path(preview)==t["preview"]
        yield pairs
    finally:
        for full,preview in pairs:
            full.close()
            preview.close()

def collect(batch,images,gen,training):
    masked=[dict(sample_id=t["sample_id"],question=t["question"],answer="__withheld__",group="digits")
            for t in batch]
    mode="box" if training else "greedy"
    rows=rollout(masked,images,mode,gen)
    count=G if training else 1
    assert len(rows)==count*len(batch)
    for i,r in enumerate(rows):
        t=batch[i//count]
        assert not r["correct"] and r["id"]==t["sample_id"]
        assert r["draw"]==(i%count if training else None)
        kind=r["group"]=t["group"]
        r["correct"]=r["reason"]=="answer" and canonical(r["pred"],kind)==canonical(t["answer"],kind)
    if training:
        score(rows)  # verify the common rollout format. optimize() applies priced() before backprop.
    return json.loads(json.dumps(rows,allow_nan=False))

def checkpoint(name):
    if name=="base":return None,real.REVISION
    if name not in ("sft","grpo"):raise ValueError(name)
    path=SFT if name=="sft" else POLICY
    done=load(path/"complete.json")
    tag=file_sha(path/"protocol.json")
    folder,meta=restore(path,tag)
    assert all(done[k]==v for k,v in meta.items())
    assert meta["step"]==(STEPS if name=="sft" else END)
    assert meta["seen"]==(N if name=="sft" else SIZES["rl"])
    cfg=load(path/"protocol.json")["config"]
    assert cfg["manifest"]==MANIFEST and cfg["revision"]==real.REVISION
    if name=="sft":
        assert cfg["code"]["mix_train"]==file_sha(Path("zoomrl/mix_train.py"))
    else:
        assert cfg["initial"]==load(SFT/"complete.json")["hash"]
    return folder,meta["hash"]

def detail(items,rows):
    assert [t["sample_id"] for t in items]==[r["id"] for r in rows]
    def part(rr):
        s=report(rr)
        return dict(**s,accuracy=s["ok"]/len(rr),
                    number_outputs=sum((r["pred"] or "").isdecimal() for r in rr))
    groups_by_name=defaultdict(list)
    pairs=defaultdict(list)
    for t,r in zip(items,rows):
        groups_by_name[t["group"]].append(r)
        if t["op"]:groups_by_name["op_"+t["op"]].append(r)
        if t["pair"]:pairs[t["pair"]].append(r)
    assert all(len(v)==2 for v in pairs.values())
    return dict(overall=part(rows),subsets={k:part(v) for k,v in groups_by_name.items()},
                pair_count=len(pairs),pair_ok=sum(all(r["correct"] for r in rr) for rr in pairs.values()))

def codes():
    names="mix_train mix_policy chart_grpo chart_grpo_train chart_grpo_full chart_report chart_eval chart_open rl2 rl_core vp_data vp_calibrate vp_verify"
    return {k:file_sha(Path("zoomrl",k+".py")) for k in names.split()}

def evaluate(name):
    import torch
    adapter,digest=checkpoint(name)
    dest=EVAL/name
    dest.mkdir(parents=True,exist_ok=True)
    tag=register(dest,dict(weights=digest,model=name,revision=real.REVISION,manifest=MANIFEST,
                           greedy=True,budget=LIMIT,batch=EVAL_BATCH,code=codes()))
    gen=None
    scores={}
    for panel in PANELS:
        items=tasks(panel)
        path=dest/panel
        path.mkdir(exist_ok=True)
        rows=[]
        for i in range(0,len(items),EVAL_BATCH):
            batch=items[i:i+EVAL_BATCH]
            f=path/f"{i:04d}.json"
            with views(batch) as images:
                if not f.exists():
                    if gen is None:
                        p,m=build(adapter)
                        gen=generate_open(p,m)
                    torch.manual_seed(402000+i)
                    fresh=collect(batch,images,gen,False)
                    replace(f,dict(protocol=tag,rows=fresh))
                doc=load(f)
                assert doc["protocol"]==tag and len(doc["rows"])==len(batch)
                for t,r,pair in zip(batch,doc["rows"],images):
                    verify(t,r,pair,True,"greedy")
                rows+=doc["rows"]
            if not i or len(rows)%240==0:print("EVAL",name,panel,len(rows),real.now(),flush=True)
        scores[panel]=detail(items,rows)
        replace(dest/(panel+".json"),dict(protocol=tag,stats=scores[panel],rows=rows))
        print("SCORE",name,panel,scores[panel]["overall"],real.now(),flush=True)
    replace(dest/"complete.json",dict(protocol=tag,weights=digest,scores=scores,at=real.now()))

def config(initial):
    return dict(manifest=MANIFEST,revision=real.REVISION,initial=initial,train="rl",questions=SIZES["rl"],
                prompts_per_batch=BA,group=G,batches=END,seed=RL_SEED,sampling=SAMPLE,
                budget=LIMIT,rule="exact normalized 1, wrong 0, invalid -0.25, minus cost for every executed zoom",
                cost=COST,floor=FLOOR,epsilon=EPS,lr=LR,clip=CLIP,kl=0,epochs=1,
                objective="one on-policy update per active batch, length-normalized assistant tokens",
                optimizer="AdamW, zero decay, gradient clip 1.0",code=codes())

def train():
    import torch
    assert G==4 and LIMIT==128 and COST==.01
    source,initial=checkpoint("sft")
    for name in ("sft","base"):
        complete=load(EVAL/name/"complete.json")
        assert complete["weights"]==checkpoint(name)[1]
        assert all(complete["scores"][k]["overall"]["n"]==SIZES[k] for k in PANELS)
    items=tasks("rl")
    POLICY.mkdir(exist_ok=True)
    tag=register(POLICY,config(initial))
    start=0
    last=None
    if (POLICY/"last.json").exists():
        source,last=restore(POLICY,tag)
        start=last["step"]
        if start==END:return
        assert last["seen"]==start*BA
    print("GRPO_START",start,END,tag,initial,real.now(),flush=True)
    p,m,params=init(source)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.)
    if last:restore_opt(POLICY,opt,last)
    gen=sampler(p,m)
    begin=time.monotonic()
    for step in range(start+1,END+1):
        tic=time.monotonic()
        batch=items[(step-1)*BA:step*BA]
        seed=RL_SEED+step
        m.eval()
        with views(batch) as images:
            torch.manual_seed(seed)
            rows=collect(batch,images,gen,True)
            sampled=time.monotonic()
            info=optimize(p,m,batch,images,rows,params,opt)
        stats=policy_stats(rows)
        record=dict(step=step,protocol=tag,seed=seed,rows=rows,stats=stats,grad=info,
                    sample_seconds=sampled-tic,seconds=time.monotonic()-tic,at=real.now())
        replace(POLICY/f"batch-{step:04d}.json",record)
        seen=min(step*BA,len(items))
        if step in (1,END) or step%25==0:save(POLICY,m,opt,step,seen,tag)
        prog=progress(POLICY,step,start,END,seen,begin)
        print("GRPO",step,seen,"ok",stats["ok"],"mixed",stats["mixed"],"calls",stats["total"],
              "norm",round(info["grad_norm"],4),"s/step",prog["seconds_per_step"],"eta",prog["eta"],flush=True)

def audit():
    items=tasks("rl")
    assert load(POLICY/"protocol.json")["config"]==config(checkpoint("sft")[1])
    tag=file_sha(POLICY/"protocol.json")
    _,meta=restore(POLICY,tag)
    assert meta["step"]==END and meta["seen"]==len(items)
    updates=0
    for step in range(1,END+1):
        doc=load(POLICY/f"batch-{step:04d}.json")
        assert doc["step"]==step and doc["protocol"]==tag and doc["seed"]==RL_SEED+step
        rows=doc["rows"]
        batch=items[(step-1)*BA:step*BA]
        assert len(rows)==len(batch)*G
        copy=json.loads(json.dumps(rows))
        priced(copy)
        assert copy==rows and policy_stats(rows)==doc["stats"]
        assert doc["grad"]["updated"]==bool(doc["stats"]["active"])
        assert doc["grad"]["supervised_tokens"]==sum(r["length"] for r in rows if r["adv"])
        updates+=int(doc["grad"]["updated"])
        with views(batch) as images:
            for t,pair,grp in zip(batch,images,groups(rows)):
                for r in grp:verify(t,r,pair,True,"box")
    assert updates>0
    replace(POLICY/"complete.json",dict(**meta,verified=real.now(),updates=updates,draws=len(items)*G))
    print("GRPO_COMPLETE",len(items),len(items)*G,updates,real.now(),flush=True)
