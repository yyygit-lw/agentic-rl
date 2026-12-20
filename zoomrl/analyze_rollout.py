"""Verify real model output and distinguish reward spread from answer improvement."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from . import real, rollout as ro
from .analyze_real import check_record
from .environment import Result

REPORT = Path("reports/roll40")


def reward(r,scheme="B"):
    assert r["mode"]=="box"
    return Result(r["pred"],r["reason"]=="answer",r["correct"],int(bool(r["call"])),r["reason"]).reward(scheme)


def advantages(values):
    """Per-question illustration, with sample standard deviation and an epsilon."""
    mu,sd = mean(values),stdev(values)
    return [(v-mu)/(sd+1e-4) for v in values] if sd else [0.0]*len(values)


def hit(r):
    return bool(r["call"]) and r["call"]["coverage"]>=0.5


def group_stats(draws):
    assert len(draws)==ro.G
    correct = sum(int(r["correct"]) for r in draws)
    a,b = ([reward(r,scheme) for r in draws] for scheme in ("A","B"))
    spread_a,spread_b = len(set(a))>1,len(set(b))>1
    mixed = 0<correct<ro.G
    boxes = {tuple(r["call"]["rect"]) for r in draws if r["call"]}
    return dict(correct=correct,all_wrong=correct==0,all_right=correct==ro.G,mixed=mixed,
                pass4=correct>0,first=bool(draws[0]["correct"]),
                hit=any(hit(r) for r in draws),hit_correct=any(hit(r) and r["correct"] for r in draws),
                mixed_hit=mixed and any(hit(r) and r["correct"] for r in draws),
                spread_A=spread_a,spread_B=spread_b,wrong_spread_B=not correct and spread_b,
                wrong_cost_only=not correct and spread_b and not spread_a,
                wrong_format=not correct and spread_a,unique_boxes=len(boxes),
                unique_answers=len({r["pred"] for r in draws if r["pred"] is not None}),
                unique_starts=len({r["turns"][0]["text"] for r in draws}))


def verify(run):
    conf = json.loads((run/"config.json").read_text())
    perf = json.loads((run/"runtime.json").read_text())
    raw = (run/"predictions.jsonl").read_bytes()
    assert real.digest(raw)==perf["sha256"]
    assert conf["scripts"]==ro.fingerprints() and conf["tasks"]==ro.SAMPLE
    assert conf["sampling"]==ro.SAMPLING and conf["seed"]==ro.SEED and conf["group_size"]==ro.G
    assert tuple(conf["controls"])==ro.CONTROLS and conf["control_decoding"]=="greedy"
    assert conf["revision"]==real.REVISION and conf["limit"]==real.LIMIT and conf["max_tool_calls"]==1
    assert conf["rules"]==[real.RULE,real.OPTION,real.BOX] and conf["tools"]==real.TOOLS["box"]
    data = ro.get_rows()
    assert len(raw.splitlines())==len(data)*(ro.G+len(ro.CONTROLS))
    records = iter(map(json.loads,raw.splitlines()))
    groups = []
    for i,t in enumerate(data):
        draws, controls = [], {}
        with ro.load_image(t) as full:
            for mode,draw,seed in ro.schedule(i):
                r = next(records)
                assert (r["mode"],r["draw"],r["seed"])==(mode,draw,seed)
                check_record(t,full,mode,r)
                turns = iter(r["turns"])
                replay = ro.play(full,t,mode,lambda *args: next(turns))
                assert next(turns,None) is None
                assert json.loads(json.dumps(replay))=={k:r[k] for k in replay}
                if mode=="box":
                    draws.append(r)
                else:
                    controls[mode] = r
        stats = group_stats(draws)
        stats.update(preview=controls["preview"]["correct"],ref=controls["box_ref"]["correct"])
        groups.append(dict(n=i+1,task=t,draws=draws,controls=controls,stats=stats))
    assert next(records,None) is None
    return groups,perf


def area(rect):
    x,y,X,Y = rect
    return (X-x)*(Y-y)


def summarize(groups):
    records = [r for g in groups for r in g["draws"]]
    flags = [g["stats"] for g in groups]
    calls = [r for r in records if r["call"]]
    count = lambda field: sum(f[field] for f in flags)
    fields = ("first","pass4","all_wrong","mixed","all_right","hit","hit_correct","mixed_hit",
              "spread_A","spread_B","wrong_spread_B","wrong_cost_only","wrong_format","preview","ref")
    hits = [r for r in calls if hit(r)]
    ratios = [area(r["call"]["rect"])/area(g["task"]["bbox"]) for g in groups for r in g["draws"] if hit(r)]
    return dict(n=len(groups),trajectories=len(records),correct=count("correct"),
                pass1_pct=round(100*count("correct")/len(records),2),
                pass4_pct=round(100*count("pass4")/len(groups),2),
                **{k:count(k) for k in fields},
                ref_and_all_wrong=sum(f["ref"] and f["all_wrong"] for f in flags),
                ref_only=sum(f["ref"] and not f["preview"] and f["all_wrong"] for f in flags),
                preview_to_ref=sum(f["ref"] and not f["preview"] for f in flags),
                ref_to_preview=sum(f["preview"] and not f["ref"] for f in flags),
                diverse_boxes=sum(f["unique_boxes"]>=2 for f in flags),
                diverse_starts=sum(f["unique_starts"]>=2 for f in flags),
                diverse_answers=sum(f["unique_answers"]>=2 for f in flags),
                calls=len(calls),direct=sum(r["reason"]=="answer" and not r["call"] for r in records),
                invalid=sum(r["reason"]!="answer" for r in records),
                invalid_after_call=sum(r["reason"]!="answer" for r in calls),
                direct_correct=sum(r["correct"] and not r["call"] for r in records),
                call_correct=sum(r["correct"] for r in calls),hit_calls=len(hits),
                hit_calls_correct=sum(r["correct"] for r in hits),
                fully_missed=sum(r["call"]["coverage"]==0 for r in calls),
                fully_missed_correct=sum(r["correct"] and r["call"]["coverage"]==0 for r in calls),
                hit_area_ratio_median=round(median(ratios),2) if ratios else None,
                mean_B=round(mean(reward(r) for r in records),5),
                hist=[sum(f["correct"]==j for f in flags) for j in range(ro.G+1)],
                reasons=dict(Counter(r["reason"] for r in records)))


def table(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_report(groups,perf,out):
    out.mkdir(parents=True,exist_ok=True)
    by_group, by_draw = [], []
    for g in groups:
        t,draws = g["task"],g["draws"]
        meta = dict(n=g["n"],id=t["sample_id"],category=t["group"],difficulty=t["source_difficulty"])
        by_group.append(dict(**meta,**g["stats"]))
        for r in draws:
            r["A"] = reward(r,"A")
            r["B"] = reward(r)
        for r,adv in zip(draws,advantages([r["B"] for r in draws])):
            r["adv"] = round(adv,5)
            by_draw.append(dict(**meta,draw=r["draw"]+1,seed=r["seed"],pred=r["pred"],answer=t["answer"],
                                correct=r["correct"],reason=r["reason"],call=bool(r["call"]),
                                bbox=r["call"]["args"]["bbox_2d"] if r["call"] else None,
                                coverage=r["call"]["coverage"] if r["call"] else None,
                                A=r["A"],B=r["B"],adv_B=r["adv"]))
    table(out/"groups.csv",by_group)
    table(out/"draws.csv",by_draw)
    report = {k:summarize([g for g in groups if k in ("all",g["task"]["group"],g["task"]["source_difficulty"])])
              for k in ("all","digits","color","easy","medium","hard")}
    report["runtime"] = perf
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Verified",len(by_draw),"draws +",len(groups)*len(ro.CONTROLS),"controls")
    print(json.dumps(report["all"],indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=ro.RUN)
    parser.add_argument("--output",type=Path,default=REPORT)
    args = parser.parse_args()
    write_report(*verify(args.run),args.output)
