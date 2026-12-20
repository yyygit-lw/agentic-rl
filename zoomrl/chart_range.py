"""Resume verified 2 MiB byte ranges for the first train shard and val/test."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import random,time,os,shutil
from .chart_fetch import ROOT,REV,FILES,check

SELECTED=tuple(FILES)[:3]
CHUNK=2*1024**2

def pull(req):
    import requests
    name,idx=req
    size=FILES[name][0]
    dst=ROOT/"chunks"/(name+f".{idx:03}")
    a=idx*CHUNK
    b=min(size,a+CHUNK)-1
    if dst.exists() and dst.stat().st_size==b-a+1:return
    for attempt in range(8):
        host=("huggingface.co","hf-mirror.com")[(idx+attempt)%2]
        target=f"https://{host}/datasets/HuggingFaceM4/ChartQA/resolve/{REV}/data/{name}"
        try:
            with requests.get(target,headers={"Range":f"bytes={a}-{b}","Accept-Encoding":"identity"},
                              stream=True,timeout=(12,35)) as r:
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b}/{size}":
                    raise ValueError(str(r.status_code))
                body=r.content
                if len(body)!=b-a+1:raise ValueError("partial")
            tmp=Path(str(dst)+".part")
            tmp.write_bytes(body)
            tmp.replace(dst)
            return
        except (OSError,ValueError) as e:
            if attempt in (2,5,7):print("retry",name[:6],idx,attempt,type(e).__name__,flush=True)
            time.sleep(attempt+1)
    raise RuntimeError((name,idx))

def main():
    (ROOT/"chunks").mkdir(parents=True,exist_ok=True)
    def indices(name):return range((FILES[name][0]+CHUNK-1)//CHUNK)
    pending=[name for name in SELECTED if not (ROOT/name).is_file()]
    tasks=[(name,i) for name in pending for i in indices(name)]
    random.Random(20261218).shuffle(tasks)
    with ThreadPoolExecutor(10) as pool:
        jobs=[pool.submit(pull,t) for t in tasks]
        for n,f in enumerate(as_completed(jobs),1):
            if n%10==0:print("ranges",n,len(tasks),flush=True)
        for f in jobs:f.result()
    for name in SELECTED:
        dst=ROOT/name
        if not dst.is_file():
            tmp=dst.with_suffix(".join")
            with tmp.open("wb") as out:
                for i in indices(name):
                    with (ROOT/"chunks"/(name+f".{i:03}")).open("rb") as inp:
                        shutil.copyfileobj(inp,out)
            check(tmp,name)
            tmp.replace(dst)
        check(dst,name)
        print("OK",name,flush=True)
if __name__=="__main__":main()
