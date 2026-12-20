"""Restore private pinned inputs to a new machine. Never change an assigned split."""
import argparse,concurrent.futures
from pathlib import Path
from .vp_data import ROOT,read,sha
from .vp_full import data

def main(n):
    from .vp_fetch import fetch,inspect
    rows=[t for subset in data().values() for t in subset]+read(ROOT/"ood-v1.jsonl")
    assert len(rows)==len({r["sha256"] for r in rows})==2170
    (ROOT/"images").mkdir(exist_ok=True)
    failures=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        for j,(r,res) in enumerate(zip(rows,pool.map(fetch,rows))):
            if res!=r:
                failures.append(r["sample_id"])
            if not (j+1)%100: print("processed",j+1,len(failures),flush=True)
    if failures:raise RuntimeError(("rerun missing or changed inputs",failures))
    print("verified",len(rows))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4,choices=range(1,9))
    main(p.parse_args().workers)
