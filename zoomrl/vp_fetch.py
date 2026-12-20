"""Download the pinned files on the GPU host. Retain only verified JPEGs for selection."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from random import Random
import threading
import time

from PIL import Image
import requests
from .vp_data import ROOT,CACHE,QUOTA,CATEGORIES,REV,SEED,previous,read,save,sha

PLAN_SHA="bf67f1d65ebbc178247fcc6d4f85be26bc0eb160b85d8fe7da8f727b3fc5f65a"
IMAGES=ROOT/"images"
LOCAL=threading.local()


def dhash(im):
    p=im.resize((9,8),Image.Resampling.LANCZOS).convert("L").tobytes()
    return sum(int(p[i]>p[i+1]) << (i-i//9) for i in range(72) if i%9<8)


def inspect(data,r):
    if len(data)!=r["bytes"] or sha(data)!=r["sha256"]:
        raise ValueError("SHA256")
    with Image.open(BytesIO(data)) as im:
        im.load()
        w,h=im.size
        if im.format!="JPEG" or im.getexif().get(274,1)!=1 or max(w,h)/min(w,h)>3:
            return "geometry"
        if r["bbox"]:
            x,y,X,Y=r["bbox"]
            if not (0<=x<X<=w and 0<=y<Y<=h and max(X-x,Y-y)<=min(w,h)):
                return "bbox"
        return dict(r,width=w,height=h,orientation=1,dhash=f"{dhash(im):016x}")


def fetch(r):
    if not hasattr(LOCAL,"session"):
        LOCAL.session=requests.Session()
    name=r["sample_id"]+".jpg"
    path=IMAGES/name
    url=f"https://huggingface.co/datasets/Mini-o3/VisualProbe_train/resolve/{REV}/data/{name}"
    if path.exists():
        return inspect(path.read_bytes(),r)
    for trial in range(4):
        try:
            response=LOCAL.session.get(url,timeout=(10,40))
            if response.status_code==429:
                time.sleep(min(90,max(10,int(response.headers.get("Retry-After","30")))))
            response.raise_for_status()
            data=response.content
            info=inspect(data,r)
            if isinstance(info,dict):
                part=path.with_suffix(".part")
                part.write_bytes(data)
                part.replace(path)
            return info
        except (requests.RequestException,ValueError,OSError) as e:
            error=type(e).__name__
            if trial<3:
                time.sleep(2**trial)
    return "unavailable_"+error


def prior_signatures():
    result=[]
    for sub in ("real80","roll40"):
        for t in read(CACHE/sub/"tasks.jsonl"):
            path=CACHE/sub/(t["sample_id"]+".jpg")
            assert sha(path.read_bytes())==t["sha256"]
            with Image.open(path) as im:
                result.append(dhash(im))
    return result


def main(workers,stage):
    assert sha((ROOT/"plan.jsonl").read_bytes())==PLAN_SHA
    IMAGES.mkdir(parents=True,exist_ok=True)
    plan=read(ROOT/"plan.jsonl")
    assert len(plan)==len(set(t["sha256"] for t in plan))==len(set(t["sample_id"] for t in plan))
    assert not {r["sha256"] for r in previous()} & {r["sha256"] for r in plan}
    queues=defaultdict(list)
    for r in plan:
        queues[r["pool"],r["group"]].append(r)
    start=time.monotonic()
    counts=Counter()
    signatures=prior_signatures()
    rejected=[]
    rng=Random(SEED)
    accepted={}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for pool,quotas in QUOTA.items():
            rows=[]
            target=dict(zip(CATEGORIES,quotas))
            frozen=ROOT/(pool+".jsonl")
            if frozen.exists():
                rows=read(frozen)
                for r in rows:
                    chk=inspect((IMAGES/(r["sample_id"]+".jpg")).read_bytes(),r)
                    assert chk==r and r["pool"]==pool
                    signatures.append(int(r["dhash"],16))
            else:
                while len(rows)<sum(quotas):
                    have=Counter(r["group"] for r in rows)
                    batch=[]
                    for k,size in target.items():
                        q=queues[pool,k]
                        n=size-have[k]
                        if len(q)<n:
                            raise ValueError(("reserve exhausted",pool,k,n,len(q),counts))
                        batch.extend(q[:n])
                        del q[:n]
                    rng.shuffle(batch)
                    print("fetch",pool,len(batch),flush=True)
                    for i,(r,res) in enumerate(zip(batch,executor.map(fetch,batch)),1):
                        if isinstance(res,dict):
                            sig=int(res["dhash"],16)
                            nearest=min((sig^s).bit_count() for s in signatures)
                            if nearest<=5:
                                res="similar"
                            else:
                                signatures.append(sig)
                                rows.append(res)
                        if isinstance(res,str):
                            rejected.append(dict(id=r["sample_id"],pool=pool,reason=res))
                            counts[res]+=1
                        if i%25==0 or i==len(batch):
                            print(pool,i,"accepted",len(rows),"rejects",dict(counts),"s",round(time.monotonic()-start),flush=True)
                print(pool,save(frozen,rows),flush=True)
            assert Counter(r["group"] for r in rows)==target
            accepted[pool]=rows
            if stage==pool:
                break
    if rejected:
        (ROOT/f"rejected-{time.time_ns()}.json").write_text(json.dumps(rejected,indent=2))
    if "remaining" in accepted:
        train=accepted["calibration"]+accepted["remaining"]
        Random(SEED+1).shuffle(train)
        print("train",save(ROOT/"train.jsonl",train))
        print("complete",len(train),len(accepted["validation"]),len(accepted["test"]),round(time.monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=12)
    parser.add_argument("--until",choices=QUOTA,default="remaining")
    args=parser.parse_args()
    main(args.workers,args.until)
