"""Fail on split leakage or inconsistent metadata. Optionally recheck all image bytes."""
import argparse
from collections import Counter
import json
from .vp_data import CACHE,ROOT,read,sha,previous,CATEGORIES,QUOTA,qkey,category,canonical,REV
from .vp_calibrate import CAL_SHA,calibration
from .real import norm


def audit(full=False):
    plan=read(ROOT/"plan.jsonl")
    index={t["sample_id"]:t for t in plan}
    assert len(index)==len(plan)==len({t["sha256"] for t in plan})
    old=previous()
    seen={t["sha256"] for t in old}
    qseen={qkey(t["question"]) for t in old}
    ids={t["sample_id"] for t in old}
    splits={s:read(ROOT/(s+".jsonl")) for s in ("train","validation","test")}
    train={t["sample_id"]:t for t in splits["train"]}
    cal=calibration()
    assert [train[t["sample_id"]] for t in cal]==cal
    assert {t["sample_id"] for t in cal}=={t["sample_id"] for t in train.values() if t["pool"]=="calibration"}
    report=dict(revision=REV,plan_sha256=sha((ROOT/"plan.jsonl").read_bytes()),calibration=CAL_SHA,
                full=full,prior=len(old),splits={})
    if full:
        from .vp_fetch import inspect,prior_signatures
        signatures=prior_signatures()
    else:
        from PIL import Image
        from .vp_fetch import dhash
        signatures=[]
        for sub in ("real80","roll40"):
            for t in read(CACHE/sub/"tasks.jsonl"):
                with Image.open(CACHE/sub/(t["sample_id"]+".jpg")) as im:
                    signatures.append(dhash(im))
    minimum=65
    for s,rows in splits.items():
        expected=QUOTA[s] if s!="train" else [x+y for x,y in zip(QUOTA["calibration"],QUOTA["remaining"])]
        counts=Counter(t["group"] for t in rows)
        assert counts==dict(zip(CATEGORIES,expected))
        for t in rows:
            key=t["sample_id"]
            assert all(t[k]==v for k,v in index[key].items())
            assert t["pool"] in (("calibration","remaining") if s=="train" else (s,))
            assert key not in ids and t["sha256"] not in seen and qkey(t["question"]) not in qseen
            seen.add(t["sha256"])
            ids.add(key)
            qseen.add(qkey(t["question"]))
            assert category(t["question"],norm(t["answer"]))==t["group"]
            assert t["orientation"]==1 and t["width"]>0 and t["height"]>0
            if t["bbox"]:
                x,y,X,Y=t["bbox"]
                assert 0<=x<X<=t["width"] and 0<=y<Y<=t["height"]
            if full:
                data=(ROOT/"images"/(key+".jpg")).read_bytes()
                assert inspect(data,index[key])==t
            sig=int(t["dhash"],16)
            dist=min((sig^prev).bit_count() for prev in signatures)
            assert dist>5,(key,dist)
            minimum=min(dist,minimum)
            signatures.append(sig)
        report["splits"][s]=dict(n=len(rows),categories=dict(counts),boxes=sum(bool(t["bbox"]) for t in rows),
            bytes=sum(t["bytes"] for t in rows),count_aliases=sum(canonical(t["answer"],t["group"])!=norm(t["answer"]) for t in rows),
            sha256=sha((ROOT/(s+".jsonl")).read_bytes()))
    report["min_dhash_distance"]=minimum
    report["unique_images"]=len(seen)-len(old)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    print(json.dumps(audit(args.full),indent=2))
