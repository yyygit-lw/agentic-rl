"""Decompose the consequences of reward centering on the actual stored rollouts."""
from .rl2 import BASE,ARMS,SEEDS,path,credit,get,PLAN,END
from .rl_metrics import csvout
from .rl_core import fingerprint
from pathlib import Path
from collections import Counter
import math,statistics

OUT=Path("reports/rl2")

def classify(g):
    n_ok=sum(r["correct"] for r in g)
    n_bad=sum(r["reason"]!="answer" for r in g)
    distinct=len({bool(r["call"]) for r in g if r["reason"]=="answer"})>1
    if n_ok==0:
        if n_bad:return "no_hit_invalid"
        return "no_hit_both" if distinct else "no_hit_same"
    if n_ok==4:return "perfect_both" if distinct else "perfect_same"
    return "mixed_both" if distinct else "mixed_same"

def profile():
    groups=[]
    summary=[]
    audit=[]
    for seed in SEEDS:
        for arm in ARMS:
            st=Counter()
            per=Counter()
            for i in range(1,END+1):
                rr=get(path(arm,seed)/f"batch-{i:03}.json")["rows"]
                for k in range(0,32,4):
                    g=rr[k:k+4]
                    name=classify(g)
                    st[name]+=1
                    per["used"]+=g[0]["std"]>0
                    per["invalid"]+=sum(x["reason"]!="answer" for x in g)
                    per["direct"]+=sum(x["reason"]=="answer" and not x["call"] for x in g)
                    per["calls"]+=sum(bool(x["call"]) for x in g)
                    per["call_ok"]+=sum(bool(x["call"]) and x["correct"] for x in g)
                    per["direct_ok"]+=sum(not x["call"] and x["correct"] for x in g)
                    per["both_mixed"]+=name=="mixed_both"
                    per["no_hit_both"]+=name=="no_hit_both"
                    # Rescore the SAME sampled trajectories under three fees, without new generations.
                    if name=="no_hit_both":
                        d=dict(seed=seed,arm=arm,batch=i,index=k//4,zooms=sum(bool(x["call"]) for x in g))
                        for cond in ["B","L","F"]:
                            credit(g,cond)
                            d[cond]=statistics.mean(r["adv"] for r in g if not r["call"])
                        audit.append(d)
                if i in [10,25,50]:
                    summary.append(dict(seed=seed,arm=arm,start={10:1,25:11,50:26}[i],last=i,**per))
                    per=Counter()
            assert sum(st.values())==400
            groups.append(dict(seed=seed,arm=arm,**st))
    csvout(OUT/"counterfactual-credit.csv",audit)
    csvout(OUT/"windows.csv",summary)
    csvout(OUT/"groups.csv",groups)
    print("all-wrong mixed legal groups",len(audit),"direct mean advantages",
        *(statistics.mean(t[k] for t in audit) for k in ("B","L","F")))

if __name__=="__main__":profile()
