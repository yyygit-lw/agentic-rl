"""A fixed short-answer subset of ChartQA for matched zoom-policy experiments."""
import json,re,random
from io import BytesIO
from pathlib import Path
from collections import Counter
from PIL import Image
from .chart_range import ROOT,REV,SELECTED,check
from .vp_data import category,sha,save,read
from . import real

OUT=Path("runs/chart1")
SIZES={"train":400,"val":96,"test":240}
SEED=20261218

def choose(q,a):
    a=real.norm(a)
    if a in ("yes","no","true","false","none","unknown","nan","na") or not re.fullmatch("[a-z]+|[0-9]+",a):
        return None
    return category(q,a)

def prepare(t):
    payload=(ROOT/"images"/(t["sample_id"]+".img")).read_bytes()
    assert sha(payload)==t["sha256"]
    with Image.open(BytesIO(payload)) as im:
        assert im.size==(t["width"],t["height"]) and im.getexif().get(274,1)==1
        full=im.convert("RGB")
    return full,real.resize(full,384)

def signature(im):
    tiny=im.convert("L").resize((17,16),Image.Resampling.LANCZOS)
    b=tiny.tobytes()
    return sum(int(b[i]>b[i+1])<<(i-i//17) for i in range(len(b)) if i%17<16)

def gather(file,split,prior):
    import pyarrow.parquet as pq
    check(ROOT/file,file)
    counts=Counter()
    candidates=[]
    for batch in pq.ParquetFile(ROOT/file).iter_batches(128):
        for r in batch.to_pylist():
            i=counts["rows"]
            counts["rows"]+=1
            q=r["query"].strip()
            if len(r["label"])!=1 or not q or "<|" in q or "<tool" in q:continue
            a=str(r["label"][0]).strip()
            kind=choose(q,a)
            if not kind:continue
            payload=r["image"]["bytes"]
            candidates.append((i,kind,q,a,r["human_or_machine"],payload))
    counts["eligible_text"]=len(candidates)
    random.Random(SEED+list(SIZES).index(split)).shuffle(candidates)
    results=[]
    seen=set()
    for i,kind,q,a,origin,payload in candidates:
        digest=sha(payload)
        if digest in seen:continue
        seen.add(digest)
        with Image.open(BytesIO(payload)) as im:
            w,h=im.size
            if max(w,h)<512 or max(w,h)>3*min(w,h) or im.getexif().get(274,1)!=1:continue
            full=im.convert("RGB")
        sig=signature(full)
        pix=sha(full.tobytes())
        if any(pix==p or (sig^s).bit_count()<=4 for p,s in prior):continue
        prior.append((pix,sig))
        key=f"cq_{split}_{i:05}"
        t=dict(sample_id=key,question=q,answer=a,group=kind,bbox=None,width=w,height=h,
               sha256=digest,pixels=pix,dhash256=f"{sig:064x}",origin=origin,split=split,source=file,row=i)
        p=ROOT/"images"/(key+".img")
        if p.exists():assert sha(p.read_bytes())==digest
        else:p.write_bytes(payload)
        results.append(t)
        if len(results)==SIZES[split]:break
    print(split,dict(counts),len(results),Counter(r["origin"] for r in results),Counter(r['group'] for r in results),flush=True)
    if len(results)!=SIZES[split]:raise ValueError("too few unique eligible images")
    return results

def data():
    splits={s:read(OUT/(s+".jsonl")) for s in SIZES}
    seen=set()
    pixels=set()
    sigs=[]
    for s,rows in splits.items():
        assert len(rows)==SIZES[s]
        for t in rows:
            assert t["split"]==s and choose(t["question"],t["answer"])==t["group"]
            sig=int(t["dhash256"],16)
            assert t["sha256"] not in seen and t["pixels"] not in pixels and all((sig^x).bit_count()>4 for x in sigs)
            sigs.append(sig)
            seen.add(t["sha256"])
            pixels.add(t["pixels"])
    return splits

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    (ROOT/"images").mkdir(exist_ok=True,parents=True)
    prior=[]
    for s,f in zip(SIZES,SELECTED):
        results=gather(f,s,prior)
        print(s,save(OUT/(s+".jsonl"),results),flush=True)
    data()
    print("DATA OK",REV,real.now())
if __name__=="__main__":main()
