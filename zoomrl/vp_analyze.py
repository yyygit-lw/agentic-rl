"""Question-level calibration. No evaluation examples are used here."""
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
from .vp_calibrate import RUN,calibration,sha,read,SEED,CATEGORIES,CAL_SHA,fingerprints
from .analyze_rollout import advantages,reward
from .real import norm
from .vp_data import ROOT,save

OUT=Path("reports/vp1")
RUNS={384:RUN,768:Path("runs/vp1-cal768")}


def group(t,control,draws,oracle):
    assert len(draws)==4 and all(d["mode"]=="box" for d in draws)
    hits=sum(r["correct"] for r in draws)
    a,b=([reward(r,s) for r in draws] for s in ("A","B"))
    ok=[r for r in draws if r["reason"]=="answer"]
    direct=[r for r in ok if not r["call"]]
    calls=[r for r in draws if r["call"]]
    both=bool(direct and any(r["call"] for r in ok))
    wins=[r for r in ok if r["correct"]]
    z_win=any(r["call"] for r in wins)
    d_win=any(not r["call"] for r in wins)
    change=len(set(b))>1
    observed=[r for r in calls if t["bbox"]]
    return dict(preview=control["correct"],hits=hits,pass4=hits>0,first=draws[0]["correct"],
                mixed=0<hits<4,all_wrong=hits==0,all_right=hits==4,
                spread_A=len(set(a))>1,spread_B=change,wrong_spread=change and hits==0,
                wrong_cost_only=change and hits==0 and len(set(a))==1,
                wrong_invalid=hits==0 and len(set(a))>1,
                direct=len(direct),direct_correct=sum(r["correct"] for r in direct),
                calls=len(calls),valid_calls=sum(r["reason"]=="answer" for r in calls),
                call_correct=sum(r["correct"] for r in calls),invalid=4-len(ok),
                has_both=both,both_and_success=both and bool(wins),
                zoom_beats_direct=z_win and any(not r["correct"] for r in direct),
                direct_beats_zoom=d_win and any(r["call"] and not r["correct"] for r in ok),
                tools_in_every_draw=len(calls)==4,
                marked=bool(t["bbox"]),ref=oracle["correct"] if oracle else None,
                ref_rescue=bool(oracle and oracle["correct"] and not hits and not control["correct"]),
                checked_calls=len(observed),covered=sum(r["call"]["coverage"]>=0.5 for r in observed),
                direct_zero=sum(r["pred"]=="0" for r in direct),
                aliases=sum(r["correct"] and r["pred"]!=norm(t["answer"]) for r in draws),
                visual=sum(turn["visual"] for r in draws for turn in r["turns"]),
                visual_final=sum(r["turns"][-1]["visual"] for r in draws),
                generated=sum(turn["generated"] for r in draws for turn in r["turns"]))


def load(side,tasks):
    path=RUNS[side]
    cfg=json.loads((path/"config.json").read_text())
    runtime=json.loads((path/"runtime.json").read_text())
    assert cfg["tasks"]==CAL_SHA and cfg["side"]==side and cfg["scripts"]==fingerprints()
    assert runtime["sha256"]==sha((path/"predictions.jsonl").read_bytes())
    raw=iter(read(path/"predictions.jsonl"))
    groups,draw_rows=[],[]
    for i,t in enumerate(tasks,1):
        ctl=next(raw)
        draws=[next(raw) for _ in range(4)]
        ref=next(raw) if t["bbox"] else None
        assert all(r["id"]==t["sample_id"] for r in [ctl,*draws]+([ref] if ref else []))
        assert ctl["mode"]=="preview" and (not ref or ref["mode"]=="box_ref")
        assert [r["draw"] for r in draws]==list(range(4))
        g=group(t,ctl,draws,ref)
        meta=dict(n=i,id=t["sample_id"],category=t["group"],side=side)
        groups.append(dict(**meta,**g))
        for r,adv in zip(draws,advantages([reward(r) for r in draws])):
            draw_rows.append(dict(**meta,draw=r["draw"]+1,answer=t["answer"],pred=r["pred"],correct=r["correct"],
                                  reason=r["reason"],call=bool(r["call"]),reward_A=reward(r,"A"),
                                  reward_B=reward(r),adv_B=round(adv,5)))
    assert next(raw,None) is None
    return groups,draw_rows,runtime


def summary(groups):
    n=len(groups)
    totals={k:sum(g[k] or 0 for g in groups) for k in groups[0] if k not in ("n","id","category","side")}
    return dict(questions=n,draws=4*n,**totals,
                draw_accuracy_pct=round(25*totals["hits"]/n,2),pass4_pct=round(100*totals["pass4"]/n,2),
                visual_per_draw=round(totals["visual"]/(4*n),2),
                hist=[sum(g["hits"]==k for g in groups) for k in range(5)])


def paired(low,high,key):
    d=4 if key=="hits" else 1
    assert [r["id"] for r in low]==[r["id"] for r in high]
    delta=[(r[key]-l[key])/d for l,r in zip(low,high)]
    rng=Random(SEED)
    boot=sorted(100*mean(rng.choices(delta,k=len(delta))) for _ in range(5000))
    return dict(up=sum(v>0 for v in delta),down=sum(v<0 for v in delta),tie=delta.count(0),
                delta_pp=round(mean(delta)*100,2),ci95=[round(boot[124],2),round(boot[4874],2)])


def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def starter(groups):
    # Only intended as a diagnostic of a future training loop. No reported test metric.
    easy=[r for r in groups if r["direct_correct"]==4]
    mixed=[r for r in groups if r["mixed"] and not r["invalid"]]
    hard=[r for r in groups if r["ref_rescue"] and r["valid_calls"]==4]
    mixed.sort(key=lambda r:(not r["both_and_success"],-r["calls"]))
    assert min(len(easy),len(mixed)//2,len(hard))>=2
    return [dict(slot=i+1,n=r["n"],id=r["id"],category=r["category"],role=label)
            for i,(label,r) in enumerate([("direct",easy[0]),("mixed",mixed[0]),("mixed",mixed[1]),
                ("hard",hard[0]),("direct",easy[1]),("mixed",mixed[2]),("mixed",mixed[3]),("hard",hard[1])])]


def main():
    tasks=calibration()
    OUT.mkdir(parents=True,exist_ok=True)
    data,stats,draws={},{},[]
    for side in RUNS:
        groups,details,perf=load(side,tasks)
        data[side]=groups
        draws.extend(details)
        stats[str(side)]={k:summary([r for r in groups if k in ("all",r["category"])]) for k in ("all",*CATEGORIES)}
        stats[str(side)]["runtime"]=perf
        print(side,stats[str(side)]["all"])
    stats["paired"]={k:paired(data[384],data[768],k) for k in ("preview","hits","mixed","pass4","both_and_success")}
    print(stats["paired"])
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")
    write_csv(OUT/"groups.csv",data[384]+data[768])
    write_csv(OUT/"draws.csv",draws)
    batch=starter(data[384])
    write_csv(OUT/"starter.csv",batch)
    save(ROOT/"starter8.jsonl",[tasks[row["n"]-1] for row in batch])


if __name__=="__main__":
    main()
