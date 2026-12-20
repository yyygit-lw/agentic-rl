"""Local-only browser report. Do not embed held-out questions, answers, or generations."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from .vp_full_metrics import REPORT
from .vp_full import OUT
from .vp_data import ROOT,read


def main():
    metrics=json.loads((REPORT/"metrics.json").read_text())
    with (REPORT/"train-groups.csv").open(encoding="utf-8-sig") as f:
        labels=list(csv.DictReader(f))
    train=read(ROOT/"train.jsonl")
    records=defaultdict(list)
    for r in read(OUT/"train"/"predictions.jsonl"):
        assert r["split"]=="train"
        records[r["id"]].append(r)
    items=[]
    for t,row in zip(train,labels,strict=True):
        assert row["id"]==t["sample_id"]
        data=records[row["id"]]
        def response(r):
            return dict(text=r["pred"] or r["reason"],ok=r["correct"],zoom=bool(r["call"]),
                        box=r["call"]["args"]["bbox_2d"] if r["call"] else None)
        items.append(dict(n=int(row["n"]),id=row["id"],question=t["question"],answer=t["answer"],
                          cat=t["group"],hits=int(row["hits"]),preds=list(map(response,data)),
                          both=row["both_and_success"]=="True",spread=row["wrong_spread"]=="True"))
    assert len(items)==1600
    payload=json.dumps(dict(metrics=metrics,items=items),separators=(",",":"),ensure_ascii=False).replace("<",r"\u003c")
    html=Path("demo/full-v1.html.in").read_text()
    assert html.count("/*DATA*/{}")==1
    (REPORT/"index.html").write_text(html.replace("/*DATA*/{}",payload))


if __name__=="__main__":
    main()
