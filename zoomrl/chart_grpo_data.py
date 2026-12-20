"""Build one novel arithmetic pair per SFT training chart. No teacher actions."""
import json
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from random import Random
from .sft_build import Guard,decode,pair_text,identity
from .sft_points import points,nearby,distant
from .sft_io import ROOT,file_sha,read,sha,view_path
from .sft_baseline import MANIFEST,load
from .vp_data import save
from . import real

OUT=Path("runs/chart-grpo-v1")
SEED=20261219
PILOT=128
BA=8
QUOTAS=("far","far","far","near")*2

def sources():
    assert file_sha(ROOT/"manifest.json")==MANIFEST
    digests=load(ROOT/"manifest.json")["sha256"]
    for key in ("sources","evidence","excluded","train"):
        assert file_sha(ROOT/(key+".jsonl"))==digests[key]
    items=read(ROOT/"sources.jsonl")
    known=defaultdict(list)
    for row in read(ROOT/"evidence.jsonl"):
        if row["split"]=="train":known[row["source"]].append(row)
    guard=Guard()
    for row in read(ROOT/"excluded.jsonl"):guard.add(row)
    for row in items:
        if row["split"]!="train":guard.add(row)
    active=[]
    for row in items:
        if row["split"]!="train":continue
        assert not guard.seen(row)
        guard.add(row)
        active.append((row,known[row["source"]]))
    assert len(active)==len(known)==3862
    return active

def pair_id(pair):
    return tuple(sorted(x["index"] for x in pair))

def candidates(arg):
    src,seen=arg
    name=src["source"]
    base=ROOT/"sources"/name
    data,csv,meta=[base.with_suffix(e).read_bytes() for e in (".png",".csv",".json")]
    im=decode(data)
    assert all(src[k]==v for k,v in identity(data,im).items())
    assert sha(csv)==src["csv_sha"] and sha(meta)==src["json_sha"]
    pts=points(im,json.loads(meta),csv)
    oldpairs={pair_id(t["points"]) for t in seen}
    oldbars={p["index"] for t in seen for p in t["points"]}
    buckets=defaultdict(list)
    for p,q in combinations(pts,2):
        if pair_id([p,q]) in oldpairs:continue
        if distant(im,p,q):kind="far"
        elif nearby(im,p,q):kind="near"
        else:continue
        novel=len({p["index"],q["index"]}-oldbars)
        buckets[kind].append((novel,p,q))
    r=Random(f"{SEED}/{name}")
    result={}
    for kind,choices in sorted(buckets.items()):
        r.shuffle(choices)
        novel,p,q=max(choices,key=lambda x:x[0])
        if r.getrandbits(1):p,q=q,p
        result[kind]=dict(source=name,sha=src["sha256"],kind=kind,novel=novel,points=[p,q],
            preview=view_path(real.resize(im,384)))
    return result

def assign(banks):
    """Half sums, half absolute differences, three distant pairs per nearby one."""
    rng=Random(SEED)
    groups=defaultdict(list)
    for bank in banks:
        if bank:groups[tuple(sorted(bank))].append(bank)
    for group in groups.values():rng.shuffle(group)
    batches=[]
    while True:
        f,n,b=(len(groups[k]) for k in (("far",),("near",),("far","near")))
        if max(0,6-f)+max(0,2-n)>b:break
        batch=[]
        for j,kind in enumerate(QUOTAS):
            single=groups[(kind,)]
            bank=(single or groups[("far","near")]).pop()
            row=bank[kind]
            batch.append(row)
        batches.append(batch)
    rng.shuffle(batches)
    result=[]
    for b in batches:
        group=[]
        for j,row in enumerate(b):
            op="sum" if j<4 else "difference"
            p,q=row["points"]
            a,v=p["value"],q["value"]
            group.append(dict(**row,sample_id="grpo_"+row["source"],group="digits",op=op,
                    question=pair_text(p,q,op,rng.randrange(3)),
                    answer=str(a+v if op=="sum" else abs(a-v))))
        rng.shuffle(group)
        result.extend(group)
    return result

def describe(items):
    return dict(n=len(items),by_op=dict(Counter(t["op"] for t in items)),
        by_distance=dict(Counter(t["kind"] for t in items)),novel_operands=dict(Counter(str(t["novel"]) for t in items)))

def verify(items,active):
    bank={s["source"]:(s,known) for s,known in active}
    assert len({t["source"] for t in items})==len({t["sample_id"] for t in items})==len(items)
    assert len(items)%BA==0
    for i in range(0,len(items),BA):
        assert Counter((t["kind"],t["op"]) for t in items[i:i+BA])=={
            ("far","sum"):3,("far","difference"):3,("near","sum"):1,("near","difference"):1}
    for t in items:
        s,known=bank[t["source"]]
        assert s["split"]=="train" and s["sha256"]==t["sha"]
        assert pair_id(t["points"]) not in {pair_id(k["points"]) for k in known}
        assert t["question"] not in {k["question"] for k in known} and "boxes" not in t
        p,q=t["points"]
        assert t["question"] in {pair_text(p,q,t["op"],j) for j in range(3)}
        a,b=p["value"],q["value"]
        assert str(a+b if t["op"]=="sum" else abs(a-b))==t["answer"]

def main():
    assert __debug__
    active=sources()
    with ProcessPoolExecutor(max_workers=4) as pool:
        banks=list(pool.map(candidates,active,chunksize=20))
    items=assign(banks)
    verify(items,active)
    assert len(items)>=PILOT+800
    OUT.mkdir(exist_ok=True)
    info={"seed":SEED,"sft_manifest":MANIFEST,"charts_with_new_pair":sum(bool(b) for b in banks),
          "code":file_sha(Path(__file__))}
    for name,portion in (("pilot",items[:PILOT]),("train",items[PILOT:])):
        info[name]=dict(sha=save(OUT/(name+".jsonl"),portion),**describe(portion))
    save(OUT/"data.jsonl",[info])
    print("DATA",json.dumps(info,sort_keys=True),flush=True)

if __name__=="__main__":main()
