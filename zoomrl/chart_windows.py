"""Training dynamics for the two ChartQA arms. No new inference."""
from collections import Counter
from .chart_report import calls,load,OUT,R,csvout

def main():
    windows=[]
    groups=[]
    for arm in ["one","open"]:
        batches=[load(OUT/arm/f"batch-{i:03}.json")["rows"] for i in range(1,51)]
        for k in range(0,50,10):
            rows=sum(batches[k:k+10],[])
            windows.append(dict(arm=arm,first=k+1,last=k+10,trajectories=len(rows),
                calls=sum(len(calls(r)) for r in rows),ok=sum(r["correct"] for r in rows),
                mixed=sum(0<sum(r["correct"] for r in rows[j:j+4])<4 for j in range(0,320,4)),
                active=sum(rows[j]["std"]>0 for j in range(0,320,4))))
        counts=Counter()
        for batch in batches:
            for i in range(0,32,4):
                g=batch[i:i+4]
                z=[r for r in g if calls(r) and r["reason"]=="answer"]
                a=[r for r in g if not calls(r) and r["reason"]=="answer"]
                if z and a:
                    counts["both"]+=1
                    if all(r["correct"] for r in g):counts["allcorrect_fee"]+=1
                    if 0<sum(r["correct"] for r in g)<4:counts["both_mixed"]+=1
                    if any(r["correct"] for r in z) and not any(r["correct"] for r in a):counts["onlyzoom"]+=1
                    if any(r["correct"] for r in a) and not any(r["correct"] for r in z):counts["onlydirect"]+=1
        groups.append(dict(arm=arm,**counts))
    csvout(R/"windows.csv",windows)
    csvout(R/"groups.csv",groups)
    print(groups)

if __name__=="__main__":main()
