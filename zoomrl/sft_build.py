"""Construct private chart demonstrations from the official train images only."""
from collections import Counter,defaultdict
from io import BytesIO
from itertools import combinations
import json
from random import Random
import re
from zipfile import ZipFile
from PIL import Image,ImageColor
from . import chart_data,real
from .sft_fetch import ARCH,REV,SHA,check
from .sft_io import ROOT,make_record
from .sft_points import points,view,distant,nearby,rect_xy
from .vp_data import save,sha

SEED=20261218
SPLITS=("train","dev","test")
BASE="ChartQA Dataset/"
FILES={"png":"png","json":"annotations","csv":"tables"}

def decode(data):
    with Image.open(BytesIO(data)) as im:
        return im.convert("RGB")

def identity(data,im):
    return dict(sha256=sha(data),pixels=sha(im.tobytes()),dhash256=f"{chart_data.signature(im):064x}")

class Guard:
    def __init__(self):
        self.files=set()
        self.pix=set()
        self.sigs=[]
    def add(self,item):
        self.files.add(item["sha256"])
        self.pix.add(item["pixels"])
        self.sigs.append(int(item["dhash256"],16))
    def seen(self,item):
        sig=int(item["dhash256"],16)
        return (item["sha256"] in self.files or item["pixels"] in self.pix or
                any((a^sig).bit_count()<=4 for a in self.sigs))

def exclusions(z):
    blocked=[]
    for s,rows in chart_data.data().items():
        for row in rows:
            blocked.append(dict(group="chart1-"+s,**{k:row[k] for k in ("sha256","pixels","dhash256")}))
    for split in ("val","test"):
        names=sorted(n for n in z.namelist() if n.startswith(BASE+split+"/png/") and n.endswith(".png"))
        if not names:raise ValueError("missing held-out images "+split)
        for name in names:
            raw=z.read(name)
            blocked.append(dict(group="official-"+split,**identity(raw,decode(raw))))
        print("protected",split,len(names),flush=True)
    return blocked

def bar_count(im,d):
    # Count only charts where every bar has visible fill and a distinct position.
    m=d["models"][0]
    if not 3<=len(m["bboxes"])<=12:return None
    for b,c in zip(m["bboxes"],m["colors"]):
        x,y,w,h=(int(b[k]) for k in ("x","y","w","h"))
        if min(w,h)<8 or x<0 or y<0 or x+w>im.width or y+h>im.height:return None
        if max(abs(a-v) for a,v in zip(im.getpixel((x+w//2,y+h//2)),ImageColor.getrgb(c)))>22:return None
    return len(m["bboxes"])

def pair_text(p,q,op,style):
    a,b=p["label"],q["label"]
    suffix=" Omit the percent sign." if p["percent"] else ""
    if op=="sum":
        return (f'What is the sum of the values for "{a}" and "{b}"?',
                f'Add the values of the bars labeled "{a}" and "{b}".',
                f'What do the figures for "{a}" and "{b}" add up to?')[style]+suffix
    if p["percent"]:
        return f'How many percentage points separate "{a}" and "{b}"?'
    return (f'What is the absolute difference between the values for "{a}" and "{b}"?',
            f'How far apart are the values of "{a}" and "{b}"? Give the absolute difference.',
            f'For "{a}" and "{b}", subtract the smaller value from the larger one.')[style]

def tasks_for(name,im,d,ps):
    rng=Random(f"chart-sft-v1/{SEED}/{name}")
    pairs=list(combinations(ps,2))
    far=[pq for pq in pairs if distant(im,*pq)]
    if not far:return []
    tasks=[]
    def add(op,targets,boxes,question,answer):
        tasks.append(dict(id=f"{name}_{len(tasks)}",source=name,op=op,points=targets,
                          boxes=boxes,question=question,answer=str(answer)))
    def pair(p,q,box=None):
        if rng.getrandbits(1):p,q=q,p
        op=rng.choice(["sum","difference"])
        a,b=p["value"],q["value"]
        boxes=[box] if box else [view(im,p),view(im,q)]
        add(op,[p,q],boxes,pair_text(p,q,op,rng.randrange(3)),a+b if op=="sum" else abs(a-b))
    # Prefer disjoint operands. Never teach the same pair twice, even in reverse.
    used=set()
    rng.shuffle(far)
    for _ in range(min(3,len(far))):
        p,q=min(far,key=lambda ab:sum(t["index"] in used for t in ab))
        far.remove((p,q))
        pair(p,q)
        used.update([p["index"],q["index"]])
    if rng.random()<.72:
        close=[]
        for p,q in pairs:
            if distant(im,p,q):continue
            box=nearby(im,p,q)
            if box and all(real.coverage(rect_xy(box,im),t["ink"])==1 for t in (p,q)):
                close.append((p,q,box))
        if close and rng.random()<.8:
            pair(*rng.choice(close))
        else:
            p=rng.choice([p for p in ps if p["index"] not in used] or ps)
            label=p["label"]
            question=rng.choice([f'What is the value shown for "{label}"?',f'Read the number on the bar labeled "{label}".'])
            if p["percent"]:question+=" Omit the percent sign."
            add("read",[p],[view(im,p)],question,p["value"])
    count=bar_count(im,d)
    if count and rng.random()<.88:
        add("count",[],[],rng.choice(["How many bars are shown in the chart?",
            "Count the bars in the plot.","How many categories are represented by bars?"]),count)
    return tasks

def summary(rows):
    return dict(episodes=len(rows),charts=len({t["source"] for t in rows}),
                calls=dict(sorted(Counter(str(len(t["boxes"])) for t in rows).items())),
                operations=dict(sorted(Counter(t["op"] for t in rows).items())),
                zooms=sum(len(t["boxes"]) for t in rows))

def corpus(z,root,guard,stats):
    inventory=set(z.namelist())
    names=sorted(n.split("/")[-1][:-5] for n in inventory if
                 re.fullmatch(BASE+r"train/annotations/two_col_\d+\.json",n))
    stats["candidate_names"]=len(names)
    for idx,name in enumerate(names):
        if idx%1000==0:print("source",idx,dict(stats),flush=True)
        paths={ext:BASE+"train/"+directory+"/"+name+"."+ext for ext,directory in FILES.items()}
        if not set(paths.values())<=inventory:stats["incomplete"]+=1;continue
        meta=z.read(paths["json"])
        d=json.loads(meta)
        if d.get("type") not in ("v_bar","h_bar"):continue
        stats["bar_charts"]+=1
        raw=z.read(paths["png"])
        im=decode(raw)
        csv=z.read(paths["csv"])
        try:
            ps=points(im,d,csv)
            if len(ps)<2:continue
            tasks=tasks_for(name,im,d,ps)
        except (KeyError,ValueError,TypeError,IndexError,UnicodeError) as exc:
            stats["invalid_"+type(exc).__name__]+=1
            if stats["invalid_"+type(exc).__name__]<=3:print("invalid",name,repr(exc)[:120],flush=True)
            continue
        if not tasks:continue
        item=identity(raw,im)
        if guard.seen(item):stats["blocked_or_duplicate"]+=1;continue
        guard.add(item)
        for ext,payload in (("png",raw),("csv",csv),("json",meta)):
            (root/"sources"/(name+"."+ext)).write_bytes(payload)
        stats["kept"]+=1
        yield dict(source=name,chart_type=d["type"],csv_sha=sha(csv),json_sha=sha(meta),**item),tasks

def partition(items):
    keys=sorted(i["source"] for i in items)
    Random(SEED).shuffle(keys)
    held=round(len(keys)*.05)
    return {k:("test" if j<held else "dev" if j<2*held else "train") for j,k in enumerate(keys)}

def main():
    check(ARCH)
    stage=ROOT.with_suffix(".building")
    if ROOT.exists():raise FileExistsError(ROOT)
    (stage/"sources").mkdir(parents=True)
    stats=Counter()
    guard=Guard()
    with ZipFile(ARCH) as z:
        blocked=exclusions(z)
        hashes={"excluded":save(stage/"excluded.jsonl",blocked)}
        for b in blocked:guard.add(b)
        pool=list(corpus(z,stage,guard,stats))
    print("selected",dict(stats),flush=True)
    if len(pool)<500:raise ValueError("inspect source filters before proceeding")
    assignment=partition([i for i,_ in pool])
    records=defaultdict(list)
    sources=[]
    evidence=[]
    for j,(item,tasks) in enumerate(pool):
        name=item["source"]
        split=assignment[name]
        sources.append(dict(split=split,**item))
        im=decode((stage/"sources"/(name+".png")).read_bytes())
        for t in tasks:
            evidence.append(dict(split=split,**t))
            records[split].append(make_record(stage,t,im))
        if j%250==0:print("materialized",j,len(evidence),flush=True)
    hashes["sources"]=save(stage/"sources.jsonl",sources)
    hashes["evidence"]=save(stage/"evidence.jsonl",evidence)
    for s in SPLITS:
        Random(f"{s}-{SEED}").shuffle(records[s])
        hashes[s]=save(stage/(s+".jsonl"),records[s])
    info=dict(revision=REV,archive_sha256=SHA,seed=SEED,filters=dict(stats),
              exclusion_groups=dict(Counter(r["group"] for r in blocked)),
              splits={s:summary([t for t in evidence if t["split"]==s]) for s in SPLITS},
              overall=summary(evidence),views=len(list(stage.glob("views/*/*.png"))),sha256=hashes)
    (stage/"manifest.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
    stage.rename(ROOT)
    print("DONE",json.dumps(info),flush=True)

if __name__=="__main__":main()
