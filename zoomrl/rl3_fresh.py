"""Independent draw from the pinned, unused photo pool for the long-run test."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from random import Random
from .vp_data import ROOT,CACHE,read,save,sha
from .vp_full import data
from .rl3 import BASE

FILE=BASE/"fresh.jsonl"
QUOTA={"count":54,"color":54,"digits":22,"word":50}
SEED=20261218

def old():
    return [t for group in data().values() for t in group]+read(ROOT/"ood-v1.jsonl")

def audit():
    picked=read(FILE)
    assert Counter(t["group"] for t in picked)==QUOTA
    prev=old()
    pilots=[t for n in ("real80","roll40") for t in read(CACHE/n/"tasks.jsonl")]
    ids={t["sample_id"] for t in prev+pilots}
    hashes={t["sha256"] for t in prev+pilots}
    signatures=[int(t["dhash"],16) for t in prev]
    plan={t["sample_id"]:t for t in read(ROOT/"plan.jsonl")}
    for t in picked:
        assert t["sample_id"] not in ids and t["sha256"] not in hashes
        for k,v in plan[t["sample_id"]].items():
            if k!="pool":assert t[k]==v
        ids.add(t["sample_id"])
        hashes.add(t["sha256"])
        sig=int(t["dhash"],16)
        assert min((sig^s).bit_count() for s in signatures)>5
        signatures.append(sig)
    return picked

def main():
    from .vp_fetch import prior_signatures,fetch,PLAN_SHA
    assert sha((ROOT/"plan.jsonl").read_bytes())==PLAN_SHA
    BASE.mkdir(exist_ok=True,parents=True)
    if FILE.exists():
        for t in audit():assert fetch(t)==t
    else:
        prev=old()
        pilots=[t for n in ("real80","roll40") for t in read(CACHE/n/"tasks.jsonl")]
        hashes={r["sha256"] for r in prev+pilots}
        ids={r["sample_id"] for r in prev+pilots}
        sigs=prior_signatures()+[int(r["dhash"],16) for r in prev]
        candidates=[r for r in read(ROOT/"plan.jsonl") if r["sha256"] not in hashes and r["sample_id"] not in ids]
        rng=Random(SEED)
        rng.shuffle(candidates)
        remaining=QUOTA.copy()
        result=[]
        reasons=Counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            while sum(remaining.values()):
                chunk=[]
                for label,n in remaining.items():
                    chosen=[t for t in candidates if t["group"]==label][:n]
                    assert len(chosen)==n,(label,n,reasons)
                    chunk.extend(chosen)
                candidates=[t for t in candidates if t not in chunk]
                for row in pool.map(fetch,chunk):
                    if not isinstance(row,dict):
                        reasons[str(row)]+=1
                        continue
                    sig=int(row["dhash"],16)
                    if min((sig^s).bit_count() for s in sigs)<=5 or row["sha256"] in hashes:
                        reasons["similar"]+=1
                        continue
                    result.append(dict(row,pool="fresh"))
                    hashes.add(row["sha256"])
                    sigs.append(sig)
                    remaining[row["group"]]-=1
                    if len(result)%30==0:print("accepted",len(result),reasons,flush=True)
        rng.shuffle(result)
        save(FILE,result)
    rows=audit()
    print("FRESH",len(rows),sum(bool(t["bbox"]) for t in rows),sha(FILE.read_bytes()))

if __name__=="__main__":main()
