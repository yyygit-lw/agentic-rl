"""Question-level pooled diagnostics for the two test variants. Keep all seeds together."""
from .rl2 import SEEDS,BASE,END,ARMS,path,PLAN,get,fingerprint
from .rl2_eval import target
from .rl_metrics import csvout,paired
from .rl2_profile import OUT
from statistics import mean
from collections import Counter

def run():
    scores=[]
    for arm in ("L","F"):
        comps=[]
        for seed in SEEDS:
            raw=get(target(arm,seed,"test"))
            n,k=raw["n"],raw["K"]
            assert n==300 and 0<k<n
            rows=raw["rows"]
            d={}
            for a,z,p in zip(rows["free"],rows["forced"],rows["preview"]):
                assert a["id"]==z["id"]==p["id"]
                picked=z if a["call"] else p
                d[a["id"]]=dict(actual=int(a["correct"]),trigger=int(picked["correct"]),
                              expected=(z["correct"]*k+p["correct"]*(n-k))/n)
            assert len(d)==n
            comps.append(d)
        ids=sorted(comps[0])
        assert all(set(c)==set(ids) for c in comps)
        for key in ("actual","trigger"):
            by_q=[mean(c[i][key]-c[i]["expected"] for c in comps) for i in ids]
            diff=paired(by_q,[0]*n)
            scores.append(dict(arm=arm,measurement=key,n=n,pp=diff["pp"],lo=diff["lo"],hi=diff["hi"]))
    csvout(OUT/"pooled.csv",scores)
    print(scores)

if __name__=="__main__":run()
