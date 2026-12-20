"""Recheck all paired predictions offline and build the CSV tables used by the report."""
import csv
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median

from .real import (DATA, MODES, get_rows, load_image, digest, coverage, rectangle, resize, rgb,
                   decode_action, reference, norm, LIMIT)

RUN = Path("runs/real80-v1")
OUTPUT = Path("reports/real80")


def load_verified():
    data = get_rows()
    conf = json.loads((RUN/"config.json").read_text())
    perf = json.loads((RUN/"runtime.json").read_text())
    records = (RUN/"predictions.jsonl").read_bytes()
    assert perf["sha256"] == digest(records)
    assert conf["script"] == digest(Path("zoomrl/real.py").read_bytes())
    assert conf["pilot"] == digest(Path("zoomrl/pilot.py").read_bytes())
    assert conf["tasks"] == digest((DATA/"tasks.jsonl").read_bytes())
    assert tuple(conf["modes"]) == MODES and conf["batch"] == 1
    logs = {}
    for line in records.splitlines():
        rec = json.loads(line)
        row = logs.setdefault(rec["id"],{})
        assert rec["mode"] not in row
        row[rec["mode"]] = rec
    assert len(logs) == len(data) == 80 and len(records.splitlines()) == 560
    return data,logs


def visual_tokens(w,h):
    """Qwen can enlarge a narrow preview or crop to satisfy the 64-token minimum."""
    assert w%32==h%32==0 and min(w,h)>0
    nw,nh = w//32,h//32
    scale = max(1,math.sqrt(64/(nw*nh)))
    return math.ceil(nw*scale)*math.ceil(nh*scale)


def check_record(task,full,mode,r):
    assert r["id"]==task["sample_id"] and r["group"]==task["group"] and r["status"]==task["status"]
    turns,call = r["turns"],r["call"]
    forced = mode in ("grid_ref","box_ref","wrong_box")
    assert len(turns)==1+int(bool(call) and not forced and turns[0]["generated"]<LIMIT)
    assert sum(t["generated"] for t in turns)<=LIMIT
    if r["reason"]=="answer":
        assert turns[-1]["eos"] and norm(turns[-1]["text"])==r["pred"]
    else:
        assert r["pred"] is None
    assert (norm(task["answer"])==r["pred"])==r["correct"]
    w,h = r["preview_size"]
    assert max(w,h)==(1152 if mode=="high" else 384)
    visual = visual_tokens(w,h)
    if call:
        if forced:
            args = reference(task,mode)
        else:
            assert mode in ("grid","box")
            action = decode_action(turns[0]["text"])
            assert action["name"]=="zoom"
            args = action["arguments"]
        assert call["args"]==args
        rect = rectangle("grid" if mode.startswith("grid") else "box",args,*full.size)
        assert rect==call["rect"] and coverage(rect,task["bbox"])==call["coverage"]
        tile = rgb(full,rect)
        assert digest(tile.tobytes())==call["crop_sha256"] and list(tile.size)==call["size"]
        if not forced:
            assert turns[0]["visual"]==visual
        visual += visual_tokens(*tile.size)
    else:
        assert not forced
    assert turns[-1]["visual"]==visual


def ci(delta):
    rng = Random(20261215)
    dist = sorted(sum(rng.choices(delta,k=len(delta)))*100/len(delta) for _ in range(2000))
    return round(dist[49],2),round(dist[1949],2)


def summarize(pairs,level,mode):
    group = [p[mode] for p in pairs]
    hits = [r for r in group if r["call"] and r["call"]["coverage"]>=0.5]
    changes = [int(r[mode]["correct"])-int(r["preview"]["correct"]) for r in pairs]
    a,b = ci(changes)
    times = sorted(r["latency_ms"] for r in group)
    n=len(group)
    calls=sum(bool(r["call"]) for r in group)
    return dict(level=level,mode=mode,n=n,correct=sum(r["correct"] for r in group),
        accuracy_pct=round(mean(r["correct"] for r in group)*100,2),
        calls=calls,coverage_at_least_half=len(hits),hit_and_correct=sum(r["correct"] for r in hits),
        full_coverage=sum(bool(r["call"]) and r["call"]["coverage"]==1 for r in group),
        any_overlap=sum(bool(r["call"]) and r["call"]["coverage"]>0 for r in group),
        invalid=sum(r["reason"]!="answer" for r in group),
        truncated=sum(r["reason"]=="truncated" for r in group),
        rescued=changes.count(1),regressed=changes.count(-1),gain_pp=round(100*mean(changes),2),
        low_pp=a,high_pp=b,visual_processed=round(mean(sum(t["visual"] for t in r["turns"]) for r in group),2),
        visual_unique=round(mean(r["turns"][-1]["visual"] for r in group),2),
        generated=round(mean(sum(t["generated"] for t in r["turns"]) for r in group),2),
        p50_ms=round(median(times),2),p95_ms=times[math.ceil(.95*n)-1])


def csv_file(filename,rows):
    with (OUTPUT/filename).open("w",encoding="utf-8-sig",newline="") as f:
        printer = csv.DictWriter(f,fieldnames=list(rows[0]))
        printer.writeheader()
        printer.writerows(rows)


def main():
    data,logs = load_verified()
    OUTPUT.mkdir(exist_ok=True,parents=True)
    results = []
    for i,task in enumerate(data,1):
        full = load_image(task)
        p = logs[task["sample_id"]]
        assert set(p)==set(MODES)
        for mode in MODES:
            check_record(task,full,mode,p[mode])
        del full
        rec = dict(n=i,id=task["sample_id"],group=task["group"],difficulty=task["source_difficulty"],
                   geometry=task["status"],reference=task["answer"])
        for mode in MODES:
            r = p[mode]
            rec[mode] = r["pred"] if r["pred"] is not None else r["reason"]
            rec[mode+"_correct"] = int(r["correct"])
            if mode in ("grid","box"):
                rec[mode+"_coverage"] = round(r["call"]["coverage"],4) if r["call"] else ""
        rec["zoom_rescue"] = int(not p["preview"]["correct"] and p["box_ref"]["correct"])
        rec["high_rescue"] = int(not p["high"]["correct"] and p["box_ref"]["correct"])
        rec["unresolved"] = int(not any(p[m]["correct"] for m in ("preview","high","grid","box"))
                                 and p["box_ref"]["correct"])
        results.append(rec)
    csv_file("by-scene.csv",results)
    csv_file("diagnostic-45.csv",[r for r in results if r["unresolved"]])
    metrics = []
    for level in ("all","color","digits","contained","crosses","easy","medium","hard"):
        group = [logs[t["sample_id"]] for t in data
                 if level in ("all",t["group"],t["status"],t["source_difficulty"])]
        metrics.extend(summarize(group,level,m) for m in MODES)
    csv_file("metrics.csv",metrics)
    print("Validated",len(results)*len(MODES),"records")
    for k in ("zoom_rescue","high_rescue","unresolved"):
        print(k,sum(r[k] for r in results),[r["n"] for r in results if r[k]])


if __name__=="__main__":
    main()
