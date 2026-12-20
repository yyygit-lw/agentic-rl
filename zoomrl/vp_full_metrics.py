"""Read frozen VP1 baseline outputs. Only train gets a question-level diagnostic table."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean
from .vp_data import CATEGORIES,sha,read,SEED
from .vp_full import data,OUT,SPLITS
from .vp_full_audit import config,chunk,check
from .vp_analyze import group,summary,write_csv
from .analyze_rollout import advantages,reward

REPORT=Path("reports/full-v1")


def verified(run,name,tasks,bs,audit):
    records=run/name/"predictions.jsonl"
    manifest=json.loads((records.parent/"manifest.json").read_text())
    rows=read(records)
    assert manifest["split"]==name and manifest["n"]==len(tasks) and len(rows)==manifest["records"]
    assert manifest["tasks"]==SPLITS[name][1]
    assert sha(records.read_bytes())==manifest["sha256"]==audit["sha256"]
    offset=0
    checks=Counter()
    for i,k in enumerate(range(0,len(tasks),bs)):
        current=tasks[k:k+bs]
        length=len(current)*6+sum(bool(t["bbox"]) for t in current)
        ordered=chunk(name,i,current,rows[offset:offset+length])
        offset+=length
        for t,rs in zip(current,ordered):
            checks.update(check(t,rs))
            yield t,rs
    assert offset==len(rows)
    assert all(v==audit[k] for k,v in checks.items())


def paired(rows):
    """Bootstrap entire questions, retaining pairing between decoding conditions."""
    delta=[int(r["greedy"])-int(r["preview"]) for r in rows]
    rng=Random(SEED)
    n=len(delta)
    scores=sorted(100*sum(rng.choices(delta,k=n))/n for _ in range(3000))
    return dict(rescued=delta.count(1),regressed=delta.count(-1),same=delta.count(0),
                gain_pp=round(100*mean(delta),3),ci95_pp=[round(scores[74],3),round(scores[2924],3)])


def process(name,entries):
    by_question=[]
    detail=[]
    for i,(t,rs) in enumerate(entries,1):
        ctl,greedy=rs[:2]
        draws=rs[2:6]
        ref=rs[6] if len(rs)==7 else None
        assert ctl["mode"]=="preview" and greedy["mode"]=="greedy"
        assert bool(ref)==bool(t["bbox"])
        if ref:
            assert ref["mode"]=="box_ref"
        row=dict(n=i,id=t["sample_id"],category=t["group"],side=384)
        row.update(group(t,ctl,draws,ref))
        row.update(greedy=greedy["correct"],greedy_call=bool(greedy["call"]),
                   greedy_call_correct=bool(greedy["call"] and greedy["correct"]),
                   greedy_direct=greedy["reason"]=="answer" and not greedy["call"],
                   greedy_invalid=greedy["reason"]!="answer",preview_invalid=ctl["reason"]!="answer",
                   preview_visual=ctl["turns"][0]["visual"],
                   greedy_visual=sum(k["visual"] for k in greedy["turns"]),
                   preview_marked=bool(ref and ctl["correct"]),greedy_marked=bool(ref and greedy["correct"]),
                   greedy_hit=bool(ref and greedy["call"] and greedy["call"]["coverage"]>=.5),
                   greedy_checked_calls=bool(ref and greedy["call"]),
                   sampled_success_via_call=any(r["call"] and r["correct"] for r in draws),
                   sampled_success_direct=any(not r["call"] and r["correct"] for r in draws),
                   both_correct=any(r["call"] and r["correct"] for r in draws) and
                                any(not r["call"] and r["correct"] for r in draws),
                   valid_mixed=0<row["hits"]<4-row["invalid"],
                   both_correct_and_wrong=bool(0<row["hits"]<4-row["invalid"] and row["has_both"]))
        by_question.append(row)
        if name=="train":
            values=[reward(r) for r in draws]
            for r,a in zip(draws,advantages(values)):
                detail.append(dict(n=i,id=t["sample_id"],category=t["group"],draw=r["draw"]+1,
                                   call=bool(r["call"]),reason=r["reason"],correct=r["correct"],
                                   pred=r["pred"],answer=t["answer"],A=reward(r,"A"),B=reward(r),
                                   advantage=round(a,6)))
    def metrics(data):
        values=summary(data)
        values["paired"]=paired(data)
        values["direct_accuracy_pct"]=round(100*values["preview"]/len(data),3)
        values["greedy_accuracy_pct"]=round(100*values["greedy"]/len(data),3)
        values["greedy_call_rate_pct"]=round(100*values["greedy_call"]/len(data),3)
        return values
    result=dict(all=metrics(by_question))
    if name=="train":
        for k in CATEGORIES:
            subset=[r for r in by_question if r["category"]==k]
            if subset:
                result[k]=metrics(subset)
    return result,by_question,detail


def main(run,report):
    cfg=config(run)
    audit=json.loads((run/"audit.json").read_text())
    assert audit["scripts"]==cfg["scripts"] and audit["audit_script"]==sha(Path("zoomrl/vp_full_audit.py").read_bytes())
    report.mkdir(parents=True,exist_ok=True)
    results={}
    train_files=None
    for name,tasks in data().items():
        it=verified(run,name,tasks,cfg["batch_questions"],audit["splits"][name])
        result,rows,detail=process(name,it)
        results[name]=result
        if name=="train":
            train_files=rows,detail
        v=result["all"]
        print(name,{k:v[k] for k in ("questions","preview","greedy","paired","hits","draws","mixed",
                       "all_wrong","all_right","pass4","greedy_call","marked","ref","both_and_success")})
    write_csv(report/"train-groups.csv",train_files[0])
    write_csv(report/"train-draws.csv",train_files[1])
    (report/"metrics.json").write_text(json.dumps(results,indent=2)+"\n")
    table=[]
    for name,result in results.items():
        values=result["all"]
        rec={k:val for k,val in values.items() if k not in ("paired","hist")}
        table.append(dict(split=name,**rec,**values["paired"]))
    write_csv(report/"splits.csv",table)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=OUT)
    parser.add_argument("--report",type=Path,default=REPORT)
    args=parser.parse_args()
    main(args.run,args.report)
