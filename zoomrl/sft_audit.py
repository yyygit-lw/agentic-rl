"""Check chart-level isolation, label arithmetic and the real crops for every episode."""
import argparse,collections,json,re,tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .sft_build import (Guard,identity,partition,decode,tasks_for,summary,SPLITS,REV,SHA,chart_data)
from .sft_io import ROOT,read,sha,make_record,file_sha,load_messages
from .sft_points import points,rect_xy,table_rows,key
from . import real

def require(ok,what):
    if not ok:raise ValueError(what)

def extract(path,digest,dest):
    require(not dest.exists(),"destination exists")
    require(file_sha(path)==digest,"bad archive checksum")
    names=set()
    with tarfile.open(path,"r:gz") as archive:
        for m in archive:
            if m.name=="sources" and m.isdir():continue
            allowed=re.fullmatch(r"sources/two_col_\d+\.(json|png|csv)|manifest\.json|(?:train|dev|test|excluded|evidence|sources)\.jsonl",m.name)
            require(allowed and m.isfile() and not m.linkname and m.name not in names and m.size<150_000_000,m.name)
            names.add(m.name)
            archive.extract(m,dest,filter="data")

def arithmetic(t,table,d,im):
    pts=t["points"]
    nums=[table[key(p["label"])] for p in pts]
    op=t["op"]
    n=len(t["boxes"])
    require(n in (0,1,2) and nums==[p["value"] for p in pts],t["id"])
    if op=="count":
        require(n==0 and not pts,t["id"])
        answer=len(d["models"][0]["x"])
    elif op=="read":
        require(n==1 and len(nums)==1,t["id"])
        answer=nums[0]
    else:
        require(op in ("sum","difference") and n>0 and len(nums)==2,t["id"])
        a,b=nums
        answer=a+b if op=="sum" else max(a,b)-min(a,b)
    require(str(answer)==t["answer"],t["id"])
    rects=[rect_xy(box,im) for box in t["boxes"]]
    for i,p in enumerate(pts):
        require(real.coverage(rects[i if n==2 else 0],p["ink"])==1,t["id"])
        require('"'+p["label"]+'"' in t["question"],t["id"])
    if n==2:require(real.coverage(*rects)==0,t["id"])

def check_source(data):
    root,item,rows,restore=data
    name=item["source"]
    require(re.fullmatch(r"two_col_\d+",name),name)
    base=root/"sources"/name
    png,raw,meta=[base.with_suffix(ext).read_bytes() for ext in (".png",".csv",".json")]
    im=decode(png)
    d=json.loads(meta)
    require(item["csv_sha"]==sha(raw) and item["json_sha"]==sha(meta),name)
    require(all(item[k]==v for k,v in identity(png,im).items()),name)
    planned=tasks_for(name,im,d,points(im,d,raw))
    require(len(rows)==len(planned),name)
    unique=set()
    table=table_rows(raw)
    for (t,row),expected in zip(rows,planned):
        require(t==dict(split=item["split"],**expected),name)
        arithmetic(t,table,d,im)
        pair=tuple(sorted(p["index"] for p in t["points"]))
        require(pair not in unique,t["id"])
        unique.add(pair)
        require(row==make_record(root,t,im,write=restore),t["id"])
        load_messages(row,root)
    return len(rows)

def audit(root,restore=False,workers=4):
    info=json.loads((root/"manifest.json").read_bytes())
    require(info["revision"]==REV and info["archive_sha256"]==SHA,"source")
    require(set(info["sha256"])==set(SPLITS)|{"excluded","sources","evidence"},"files")
    for name,digest in info["sha256"].items():
        require(file_sha(root/(name+".jsonl"))==digest,name)
    blocked=read(root/"excluded.jsonl")
    require(dict(collections.Counter(i["group"] for i in blocked))==info["exclusion_groups"],"blocked groups")
    guard=Guard()
    for item in blocked:guard.add(item)
    for s,rows in chart_data.data().items():
        require([(i["sha256"],i["pixels"],i["dhash256"]) for i in blocked if i["group"]=="chart1-"+s]==
                [(i["sha256"],i["pixels"],i["dhash256"]) for i in rows],"prior "+s)
    sources=read(root/"sources.jsonl")
    assign=partition(sources)
    for item in sources:
        require(assign[item["source"]]==item["split"] and not guard.seen(item),item["source"])
        guard.add(item)
    ev=read(root/"evidence.jsonl")
    require(len({i["id"] for i in ev})==len(ev) and summary(ev)==info["overall"],"totals")
    groups=collections.defaultdict(list)
    for s in SPLITS:
        rows=read(root/(s+".jsonl"))
        index={r["id"]:r for r in rows}
        tasks=[t for t in ev if t["split"]==s]
        require(len(rows)==len(index)==len(tasks) and summary(tasks)==info["splits"][s],s)
        for t in tasks:groups[t["source"]].append((t,index[t["id"]]))
    require(set(groups)==set(assign),"chart keys")
    print("split isolation OK",info["exclusion_groups"],flush=True)
    args=((root,item,groups[item["source"]],restore) for item in sources)
    total=0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,n in enumerate(pool.map(check_source,args,chunksize=12),1):
            total+=n
            if i%500==0:print("replayed",i,total,flush=True)
    require(total==len(ev) and len(list(root.glob("views/*/*.png")))==info["views"],"view totals")
    if (root/"encoding.jsonl").exists():
        result,=read(root/"encoding.jsonl")
        for s in SPLITS:
            require(result[s]["sha256"]==info["sha256"][s] and
                    result[s]["episodes"]==info["splits"][s]["episodes"] and
                    {k:v["episodes"] for k,v in result[s]["calls"].items()}==info["splits"][s]["calls"] and
                    all(v["target_max"]<=128 for v in result[s]["calls"].values()),"encoding "+s)
        print("processor summary matched",flush=True)
    print("REPLAY OK",total,"manifest",file_sha(root/"manifest.json"),flush=True)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--archive",type=Path)
    cli.add_argument("--digest")
    cli.add_argument("--workers",type=int,default=4)
    cli.add_argument("--replay-staging",action="store_true")
    args=cli.parse_args()
    if args.archive or args.replay_staging:
        require(not ROOT.exists(),"dataset already exists")
        staging=ROOT.with_suffix(".restoring")
        if args.archive:extract(args.archive,args.digest,staging)
        audit(staging,True,args.workers)
        staging.rename(ROOT)
    else:audit(ROOT,False,args.workers)

if __name__=="__main__":main()
