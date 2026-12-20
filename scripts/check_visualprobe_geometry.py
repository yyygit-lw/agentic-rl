"""Fetch only JPEG headers for selected training IDs. No local image copies."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter

import requests
from PIL import ImageFile

root = Path(__file__).resolve().parents[1]
audit = json.loads((root/"reports/public-data-check.json").read_text())
repo, rev, _ = audit["sources"]["visual"]
_, hr, hf = audit["sources"]["human"]
rows = list(csv.DictReader((root/"reports/visualprobe-pilot-ids.csv").open()))
traces = {t["sample_id"]: t for t in map(json.loads,(root/"data/public-cache"/(hr+"-"+Path(hf).name)).read_text().splitlines())}


def check(row):
    trace = traces[row["sample_id"]]
    filename = trace["image"]
    assert Path(filename).name == filename and filename.endswith(".jpg")
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/data/{filename}"
    for attempt in range(3):
        try:
            headers = {"Range":"bytes=0-65535"} if attempt == 0 else {}
            with requests.get(url, headers=headers, stream=True,timeout=25) as r:
                r.raise_for_status()
                parser = ImageFile.Parser()
                for index, data in enumerate(r.iter_content(8192)):
                    parser.feed(data)
                    if parser.image or index >= 7:
                        break
                if not parser.image:
                    return dict(**row,status="no_header")
                w,h = parser.image.size
                x,y,X,Y = trace["final_bboxes_pixels"][0]
                if not (0 <= x < X <= w and 0 <= y < Y <= h):
                    state = "out_of_bounds"
                elif int(x*3/w) == int((X-1)*3/w) and int(y*3/h) == int((Y-1)*3/h):
                    state = "contained"
                else:
                    state = "crosses"
                return dict(**row,width=w,height=h,status=state)
        except requests.RequestException:
            continue
    return dict(**row,status="network_failure")


if __name__ == "__main__":
    output = root/"reports/visualprobe-geometry.csv"
    cache = {}
    if output.is_file():
        with output.open() as f:
            cache = {i["sample_id"]: i for i in csv.DictReader(f) if i["status"] in ("contained","crosses")}
    def probe(row):
        return cache.get(row["sample_id"]) or check(row)
    with ThreadPoolExecutor(5) as pool:
        checks = list(pool.map(probe,rows))
    with (root/"reports/visualprobe-geometry.csv").open("w",newline="") as file:
        w = csv.DictWriter(file,fieldnames=[*rows[0],"width","height","status"])
        w.writeheader()
        w.writerows(checks)
    print(Counter(i["status"] for i in checks),Counter((i["group"],i["status"]) for i in checks))
