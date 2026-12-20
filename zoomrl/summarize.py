"""Audit the raw pilot and regenerate paired summaries. No model or GPU needed."""
from pathlib import Path
from statistics import mean, median
from random import Random
import csv
import json

from .environment import Episode, Result
from .pilot import decode_action, forced_cell
from .scenes import digest

DATA = Path("data/pilot-v1")
BASE = Path("runs/base-pilot-v1b")
PROBE = Path("runs/base-cost-probe")
REPORT = Path("reports")
ROWS = [json.loads(line) for line in (DATA/"tasks.jsonl").read_text().splitlines()]


def load_run(path):
    config = json.loads((path/"config.json").read_text())
    runtime = json.loads((path/"runtime.json").read_text())
    raw = (path/"predictions.jsonl").read_bytes()
    assert digest(raw) == runtime["predictions_sha256"]
    assert digest((DATA/"tasks.jsonl").read_bytes()) == config["data_sha256"]
    assert digest(Path("zoomrl/pilot.py").read_bytes()) == config["script_sha256"]
    assert digest(Path("zoomrl/environment.py").read_bytes()) == config["environment_sha256"]
    if path == PROBE:
        meta = json.loads((path/"probe.json").read_text())
        assert digest(Path("zoomrl/cost_probe.py").read_bytes()) == meta["sha256"]
    predictions = [json.loads(line) for line in raw.splitlines()]
    assert len(predictions) == len(ROWS)*len(config["modes"])
    runs = {}
    for mode in config["modes"]:
        records = [p for p in predictions if p["mode"] == mode]
        for task, log in zip(ROWS, records, strict=True):
            assert task["scene_id"] == log["scene_id"] and task["answer"] == log["answer"]
            assert task["difficulty"] == log["difficulty"] and task["target_cell"] == log["target"]
            ep = Episode(DATA, task)
            if mode in ("oracle", "wrong"):
                r, c = forced_cell(mode, task)
                ep.step({"name": "zoom", "arguments": {"row": r, "col": c}})
            for turn in log["turns"]:
                assert turn["visual_tokens"] == (1 + ep.calls)*144
                action = turn["raw"] if mode == "preview" else decode_action(turn["raw"])
                ep.step(action, truncated=not turn["eos"])
            assert ep.result == Result(*(log[k] for k in ("prediction","valid","correct","calls","reason")))
            if ep.calls:
                args = ep.messages[1]["tool_calls"][0]["function"]["arguments"]
                assert log["cell"] == [args["row"],args["col"]]
                assert log["hit"] == (log["cell"] == task["target_cell"])
                assert log["crop_sha256"] == digest(ep.messages[2]["content"][0]["image"].tobytes())
            row = ep.result
            log["reward_B"] = row.reward("B")
        runs[mode] = records
    return runs


def interval(differences):
    rng = Random(20261215)
    means = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return round(100*means[49], 2), round(100*means[1949], 2)


def save_csv(filename, rows):
    with (REPORT/filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def summarize():
    runs = load_run(BASE)
    runs["cost_prompt"] = load_run(PROBE)["free"]
    REPORT.mkdir(exist_ok=True)
    summaries, table = [], []
    for mode, logs in runs.items():
        for level in ("all", "easy", "hard"):
            indices = [i for i,r in enumerate(logs) if level in ("all", r["difficulty"])]
            group = [logs[i] for i in indices]
            diffs = [int(logs[i]["correct"])-int(runs["preview"][i]["correct"]) for i in indices]
            lo, hi = interval(diffs)
            hits = [r for r in group if r["hit"]]
            lats = sorted(r["latency_ms"] for r in group)
            summaries.append(dict(
                mode=mode,level=level,n=len(group),correct=sum(x["correct"] for x in group),
                acc_pct=round(100*mean(x["correct"] for x in group),2),
                calls=sum(x["calls"] for x in group),hit=len(hits),
                read_after_hit=sum(x["correct"] for x in hits),
                invalid=sum(not x["valid"] for x in group),
                truncated=sum(x["reason"]=="truncated" for x in group),
                rescued=diffs.count(1),regressed=diffs.count(-1),delta_pp=100*mean(diffs),
                ci_low=lo,ci_high=hi,
                mean_B=round(mean(x["reward_B"] for x in group),5),
                p50_ms=round(median(lats),1),p95_ms=lats[len(group)*95//100-1],
                avg_gen_tokens=round(mean(sum(t["generated_tokens"] for t in x["turns"]) for x in group),2),
                avg_visual_processed=mean(sum(t["visual_tokens"] for t in x["turns"]) for x in group),
                avg_visual_unique=mean(144*(1+x["calls"]) for x in group)))
    for i, row in enumerate(ROWS):
        record = dict(number=i+1,scene_id=row["scene_id"],level=row["difficulty"],
                      question=row["question"],answer=row["answer"],target=str(row["target_cell"]))
        for name, logs in runs.items():
            x = logs[i]
            record[name] = x["prediction"] if x["valid"] else x["reason"]
            if name != "preview":
                record[name+"_cell"] = str(x["cell"]) if x["calls"] else "direct"
        table.append(record)
    save_csv("pilot-summary.csv", summaries)
    save_csv("pilot-by-scene.csv", table)
    for name in ("free","cost_prompt"):
        for level in ("easy", "hard"):
            print(name, level, "direct", [(i+1,x["correct"]) for i,x in enumerate(runs[name])
                                           if not x["calls"] and x["difficulty"]==level])
            print(name, level, "wrong", [(i+1,x["cell"],x["prediction"]) for i,x in enumerate(runs[name])
                                          if not x["correct"] and x["difficulty"]==level])


if __name__ == "__main__":
    summarize()
