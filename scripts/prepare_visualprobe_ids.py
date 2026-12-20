"""Pick a small train-only feasibility sample. Export IDs, no answers or pixels."""
import csv
from pathlib import Path
from random import Random
import hashlib
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
audit = json.loads((ROOT/"reports/public-data-check.json").read_text())


def read(key):
    _, revision, filename = audit["sources"][key]
    payload = (ROOT/"data/public-cache"/(revision+"-"+Path(filename).name)).read_bytes()
    if hashlib.sha256(payload).hexdigest() != audit["sha256"][key]:
        raise ValueError("Annotation version mismatch")
    return payload


visual = {r["doc_id"]: r for r in json.loads(read("visual"))}
colors = "red orange yellow green blue purple pink brown black white gray".split()
candidates = []
for line in read("human").splitlines():
    trace = json.loads(line)
    idx = trace["sample_id"]
    qa = visual[idx]
    status = trace["task_evaluation"]
    if status["is_ambiguous"] or len(trace["final_bboxes_pixels"]) != 1:
        continue
    assert Path(qa["images"][0]).name == trace["image"]
    assert qa["problem"].strip() == trace["question"].strip()
    assert qa["solution"].strip() == trace["answer"].strip()
    x1,y1,x2,y2 = trace["final_bboxes_pixels"][0]
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        continue
    ans = qa["solution"].strip().lower()
    if ans.isascii() and ans.isdecimal() and len(ans) <= 4:
        kind = "digits"
    elif ans in colors:
        kind = "color"
    else:
        continue
    candidates.append(dict(sample_id=idx, group=kind, source_difficulty=status["difficulty_level"]))

rng = Random(20261215)
sample = []
for kind in ("digits", "color"):
    for level, count in (("easy",10), ("medium",20), ("hard",10)):
        pool = [r for r in candidates if r["group"] == kind and r["source_difficulty"] == level]
        sample.extend(rng.sample(pool,count))
rng.shuffle(sample)
assert len(set(visual[r["sample_id"]]["images"][0] for r in sample)) == len(sample) == 80
with (ROOT/"reports/visualprobe-pilot-ids.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sample[0]))
    w.writeheader()
    w.writerows(sample)
print("candidates", Counter(r["group"] for r in candidates))
print("sample", Counter((r["group"],r["source_difficulty"]) for r in sample))
