"""Assign only ChartQA train images. Previously trained images can never be held out."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import json, re
from zipfile import ZipFile
from .sft_build import Guard, BASE, identity, ARCH, SHA, check, decode
from .sft_io import ROOT as V1, read, file_sha
from .vp_data import save
from .chart_data import choose
from .sft_baseline import MANIFEST

ROOT = V1.parent/"chart_mix_v2"
TR = BASE+"train/"
SEED = 20261219
FRESH = Path("runs/generalization-v1/fresh.jsonl")
SPLITS = ("train","dev","test")

def blacklist():
    assert file_sha(V1/"manifest.json")==MANIFEST
    manifest = json.loads((V1/"manifest.json").read_bytes())
    for part in ("sources","excluded"):
        assert file_sha(V1/(part+".jsonl"))==manifest["sha256"][part]
    assert file_sha(FRESH)=="74d5fa8dfaac0902e1576bf04a663cf3aa236fe82a859bb2dcde56aa3cf6dc94"
    blocked = read(V1/"excluded.jsonl")+read(FRESH)
    prev = read(V1/"sources.jsonl")
    blocked.extend(t for t in prev if t["split"]!="train")
    return blocked, {t["source"]:t for t in prev if t["split"]=="train"}

def native(z):
    result=defaultdict(list)
    for origin in ("human","augmented"):
        rows=json.loads(z.read(TR+"train_"+origin+".json"))
        for i,r in enumerate(rows):
            q,a=r["query"].strip(),str(r["label"]).strip()
            if not 6<=len(q)<=260 or any(x in q for x in ("<",">","\n","\r","|")):continue
            group=choose(q,a)
            if not group or not re.fullmatch("[A-Za-z]+|[0-9]+",a):continue
            result[Path(r["imgname"]).stem].append(dict(question=q,answer=a,group=group,origin=origin,row=i))
    return result

def assign(rows):
    buckets=defaultdict(list)
    for r in rows:
        if r["prior"]:
            r["split"]="train"
        else:
            buckets[(r["family"],r["native"])].append(r)
    for tag,items in sorted(buckets.items()):
        Random(f"{SEED}/{tag}").shuffle(items)
        n=round(len(items)*.1)
        for i,t in enumerate(items):
            t["split"]="dev" if i<n else "test" if i<2*n else "train"
    return rows

def index():
    assert __debug__
    ROOT.mkdir(parents=True, exist_ok=True)
    check(ARCH)
    blocked,train=blacklist()
    seen=Guard()
    for t in blocked:seen.add(t)
    for t in train.values():
        assert not seen.seen(t)
        seen.add(t)
    rows=[]
    with ZipFile(ARCH) as z:
        qa=native(z)
        paths=sorted(s for s in z.namelist() if s.startswith(TR+"png/") and s.endswith(".png"))
        for i,path in enumerate(paths):
            if i%3000==0:print("INDEX",i,len(rows),flush=True)
            name=Path(path).stem
            if not re.fullmatch("[a-zA-Z0-9_-]+",name):continue
            family="multi" if name.startswith("multi_col_") else "single" if name.startswith("two_col_") else "other"
            if family=="other" and name not in qa:continue
            if name in train:
                desc={k:train[name][k] for k in ("sha256","pixels","dhash256")}
            else:
                raw=z.read(path)
                im=decode(raw)
                if max(im.size)<512 or max(im.size)>3*min(im.size):continue
                desc=identity(raw,im)
                if seen.seen(desc):continue
                seen.add(desc)
            rows.append(dict(source=name,prior=name in train,family=family,native=bool(qa.get(name)),**desc))
    assert sum(t["prior"] for t in rows)==len(train)
    assign(rows)
    print("INDEXED",len(rows),save(ROOT/"index.jsonl",rows))
    print(Counter((t["split"],t["family"],t["native"]) for t in rows))

if __name__=="__main__":
    index()
