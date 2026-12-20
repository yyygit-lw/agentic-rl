"""Render local inference records as a standalone, offline learning aid."""
import base64
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
root = folder.parent
data = root/"data/pilot-v1"
items = []
lookup = {}
for i, line in enumerate((data/"tasks.jsonl").read_text().splitlines(), 1):
    row = json.loads(line)
    item = {k: row[k] for k in ("question", "answer", "target_cell", "difficulty")}
    item["n"] = i
    for kind, key in [("thumbnail","preview_ref"), ("original","image_ref")]:
        item[kind] = "data:image/png;base64,"+base64.b64encode((data/row[key]).read_bytes()).decode()
    lookup[row["scene_id"]] = item
    items.append(item)
for name in ("base-pilot-v1b", "base-cost-probe"):
    for line in (root/"runs"/name/"predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        lookup[row["scene_id"]][row["mode"] if name.endswith("v1b") else "cost"] = row
page = (folder/"pilot.html.in").read_text().replace("/*DATA*/[]", json.dumps(items, ensure_ascii=False))
(root/"reports/pilot.html").write_text(page)
