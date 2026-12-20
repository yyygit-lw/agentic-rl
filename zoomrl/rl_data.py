"""Deterministic train-only curriculum and disjoint photos for a preview resolution shift."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, random, json
from .vp_data import ROOT,save,sha,read,CATEGORIES,SEED
from .vp_full import SPLITS

def course():
    path=ROOT/"train.jsonl"
    assert sha(path.read_bytes())==SPLITS["train"][1]
    by_id={r["sample_id"]:{} for r in read(path)}
    src=Path("runs/vp1-full-v1/train/predictions.jsonl")
    assert sha(src.read_bytes())==json.loads(src.with_name("manifest.json").read_text())["sha256"]
    for r in read(src):
        assert r["split"]=="train"
        by_id[r["id"]].setdefault(r["mode"],[]).append(r)
    pools=defaultdict(list)
    for key,rows in by_id.items():
        s=rows["box"]
        assert [r["draw"] for r in s]==list(range(4))
        if all(r["correct"] for r in s):
            group="easy"
        elif any(r["correct"] for r in s) and any(r["reason"]=="answer" and not r["correct"] for r in s):
            group="zoom" if any(r["correct"] and r["call"] for r in s) else "direct"
        elif not any(r["correct"] for r in s) and any(r["correct"] for r in rows.get("box_ref",[])):
            group="recover"
        else:
            group="other"
        pools[group].append(key)
    rng=random.Random(SEED+37)
    decks=defaultdict(list)
    def draw(group,n):
        out=[]
        while len(out)<n:
            if not decks[group]:
                decks[group]=sorted(pools[group])
                rng.shuffle(decks[group])
            if decks[group][-1] in out:
                decks[group].insert(0,decks[group].pop())
            out.append((decks[group].pop(),group))
        return out
    steps=[]
    for i in range(200):
        batch=draw("easy",1)+draw("zoom",2)+draw("direct",2)+draw("recover",1)+draw("other",2)
        rng.shuffle(batch)
        assert len({x for x,_ in batch})==8
        steps.append(dict(step=i+1,ids=[x for x,_ in batch],strata=[g for _,g in batch]))
    counts=Counter(x for s in steps for x in s["ids"])
    print("train", {k:len(v) for k,v in pools.items()},len(counts),Counter(counts.values()),save(ROOT/"course-v1.jsonl",steps))

def ood():
    from .vp_fetch import fetch,prior_signatures,PLAN_SHA
    from .vp_full import data
    plan=ROOT/"plan.jsonl"
    assert sha(plan.read_bytes())==PLAN_SHA
    used=[r for rows in data().values() for r in rows]
    hashes={r["sha256"] for r in used}
    sigs=prior_signatures()+[int(r["dhash"],16) for r in used]
    need=dict(zip(CATEGORIES,[36,36,14,34]))
    choices=[r for r in read(plan) if r["sha256"] not in hashes]
    rng=random.Random(SEED+38)
    rng.shuffle(choices)
    rows=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        while sum(need.values()):
            batch=[]
            for g,n in need.items():
                picks=[r for r in choices if r["group"]==g][:n]
                assert len(picks)==n
                batch.extend(picks)
            choices=[r for r in choices if r not in batch]
            for t in pool.map(fetch,batch):
                if not isinstance(t,dict) or t["sha256"] in hashes:
                    continue
                sig=int(t["dhash"],16)
                if min((s^sig).bit_count() for s in sigs)<=5:
                    continue
                sigs.append(sig)
                hashes.add(t["sha256"])
                rows.append(dict(t,pool="ood"))
                need[t["group"]]-=1
                if len(rows)%20==0: print("ood images",len(rows),flush=True)
    rng.shuffle(rows)
    assert len(rows)==120
    print("ood",save(ROOT/"ood-v1.jsonl",rows))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--ood",action="store_true")
    ood() if p.parse_args().ood else course()
