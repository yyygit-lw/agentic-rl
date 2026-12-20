"""Build the private VisualProbe split plan offline. Fetch and validate it separately."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
import re

from .real import norm

CACHE = Path("data/public-cache")
ROOT = CACHE/"vp1"
SEED = 20261217
REV = "5bab6af0c60cb9d8c2a39191407bbca2f2f94dd0"
CATEGORIES = ("count","color","digits","word")
QUOTA = {"calibration":[30,30,12,28], "validation":[45,45,18,42],
         "test":[90,90,36,84], "remaining":[450,450,180,420]}
NUMBERS = dict(zip(("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                    "fifteen sixteen seventeen eighteen nineteen twenty").split(),map(str,range(21))))
NUMBERS.update(thirty="30",forty="40",fifty="50",sixty="60",seventy="70",eighty="80",ninety="90",hundred="100")
COLORS = set("red orange yellow green blue purple pink brown black white gray gold silver golden cyan khaki magenta".split())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def save(path,rows):
    body = b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rows)
    if path.exists():
        if path.read_bytes()!=body:
            raise RuntimeError("New dataset version required for "+str(path))
    else:
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(path)
    return sha(body)


def canonical(pred,kind):
    if pred is None:
        return None
    p = norm(pred)
    return NUMBERS.get(p,p) if kind=="count" else p


def category(q,a):
    if not re.fullmatch(r"[0-9]+|[a-z]+",a):
        return None
    if re.search(r"\b(?:how many|count the|count of)\b",q,re.I):
        return "count" if a in NUMBERS or re.fullmatch(r"[0-9]{1,3}",a) else None
    if a.isdecimal():
        return "digits"
    if a in COLORS and re.search("colou?r",q,re.I):
        return "color"
    if a in ("a","the","of","at","an","to","and","on","in","or","is","it","as","by","bule"):
        return None
    return "word"


def qkey(q):
    return re.sub(r"\W+"," ",q.casefold()).strip()


def previous():
    rows = [r for sub in ("real80","roll40") for r in read(CACHE/sub/"tasks.jsonl")]
    assert len({r["sha256"] for r in rows})==120
    return rows


def make_plan():
    audit=json.loads(Path("reports/public-data-check.json").read_text())
    def annotation(k):
        _,rev,src=audit["sources"][k]
        b=(CACHE/(rev+"-"+Path(src).name)).read_bytes()
        assert sha(b)==audit["sha256"][k]
        return b
    files=json.loads((CACHE/(REV+"-files.json")).read_text())
    assert files["sha"]==REV==audit["sources"]["visual"][1]
    info={i["rfilename"]:i["lfs"] for i in files["siblings"] if "lfs" in i}
    traces={r["sample_id"]:r for r in map(json.loads,annotation("human").splitlines())}
    prev=previous()
    used={r["sha256"] for r in prev}
    qs={qkey(r["question"]) for r in prev}
    rng=Random(SEED)
    choices=[]
    raw=json.loads(annotation("visual"))
    rng.shuffle(raw)
    for t in raw:
        key=t["doc_id"]
        assert re.fullmatch(r"visual_probe_train_\d+",key)
        assert t["images"]==["VisualProbe_train/data/"+key+".jpg"]
        blob=info["data/"+key+".jpg"]
        q=t["problem"].replace("<image>","").strip()
        a=norm(t["solution"])
        kind=category(q,a)
        if not kind or blob["sha256"] in used or not q or "<" in q or ">" in q or len(q)>420:
            continue
        if re.search(r"\b"+re.escape(a)+r"\b",q,re.I):
            continue
        box=level=None
        if key in traces:
            tr=traces[key]
            assert tr["image"]==key+".jpg" and tr["question"].strip()==t["problem"].strip()
            assert tr["answer"].strip()==t["solution"].strip()
            ev=tr["task_evaluation"]
            if ev["is_ambiguous"] or len(tr["final_bboxes_pixels"])!=1:
                continue
            box=tr["final_bboxes_pixels"][0]
            x,y,X,Y=box
            if not (0<=x<X and 0<=y<Y):
                continue
            level=ev["difficulty_level"]
        choices.append(dict(sample_id=key,question=q,answer=t["solution"].strip(),group=kind,bbox=box,
                            source_difficulty=level,sha256=blob["sha256"],bytes=blob["size"]))
    pools=defaultdict(list)
    for t in sorted(choices,key=lambda r:r["bbox"] is None):
        if t["sha256"] in used or qkey(t["question"]) in qs:
            continue
        used.add(t["sha256"])
        qs.add(qkey(t["question"]))
        pools[t["group"]].append(t)
    print("unique",[(k,len(pools[k]),sum(bool(t["bbox"]) for t in pools[k])) for k in CATEGORIES])
    plan=[]
    for j,k in enumerate(CATEGORIES):
        pool=pools[k]
        rng.shuffle(pool)
        required=sum(quotas[j] for quotas in QUOTA.values())
        if len(pool)<required:
            raise ValueError((k,len(pool),required))
        # Preassign disjoint pools including replacements, with no inference feedback.
        for split,quotas in QUOTA.items():
            size=quotas[j] if split=="calibration" else round(quotas[j]*(len(pool)/required))
            if split=="calibration":
                size=quotas[j]+4
                marked=[r for r in pool if r["bbox"]]
                plain=[r for r in pool if not r["bbox"]]
                n=[6,7,2,10][j]
                subset=marked[:n]+plain[:quotas[j]-n]
                assert len(subset)==quotas[j]
                rng.shuffle(subset)
                pool=[r for r in pool if r not in subset]
                subset.extend(pool[:4])
                pool=pool[4:]
            else:
                if split=="remaining":
                    size=len(pool)
                subset,pool=pool[:size],pool[size:]
            assert len(subset)>=quotas[j]
            required-=quotas[j]
            for rank,t in enumerate(subset):
                plan.append(dict(t,pool=split,rank=rank))
    ROOT.mkdir(exist_ok=True,parents=True)
    print("plan",save(ROOT/"plan.jsonl",plan),Counter((r["pool"],r["group"]) for r in plan))
    print("requested GB",sum(r["bytes"] for r in plan if r["rank"]<QUOTA[r["pool"]][CATEGORIES.index(r["group"])])/1e9)


if __name__=="__main__":
    make_plan()
