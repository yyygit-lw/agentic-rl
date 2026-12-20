"""Build the standalone human practice page using only the pilot scenes."""
import base64
import json
from pathlib import Path

directory = Path(__file__).resolve().parent
pilot = directory.parent / "data/pilot-v1"


def uri(path):
    return "data:image/png;base64," + base64.b64encode((pilot/path).read_bytes()).decode()


items = []
for line in (pilot/"tasks.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["split"] != "pilot":
        raise ValueError("Only pilot items are allowed in this demo")
    items.append(dict(question=row["question"], answer=row["answer"], cell=row["target_cell"],
                      preview=uri(row["preview_ref"]), full=uri(row["image_ref"])))
template = (directory/"template.html").read_text()
(directory/"practice.html").write_text(template.replace("/*PILOT*/[]", json.dumps(items, ensure_ascii=False)))
