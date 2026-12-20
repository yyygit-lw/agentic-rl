"""Pin the 80 preregistered VisualProbe training IDs. Keep source images private."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT/"data/public-cache/real80"
DIR.mkdir(parents=True, exist_ok=True)
audit = json.loads((ROOT/"reports/public-data-check.json").read_text())
repo, revision, _ = audit["sources"]["visual"]
_, rev, name = audit["sources"]["human"]
raw = (DIR.parent/(rev+"-"+Path(name).name)).read_bytes()
assert hashlib.sha256(raw).hexdigest() == audit["sha256"]["human"]
human = {r["sample_id"]: r for r in map(json.loads,raw.splitlines())}
selected = list(csv.DictReader((ROOT/"reports/visualprobe-geometry.csv").open()))
assert len({r["sample_id"] for r in selected}) == len(selected) == 80


def get_image(row):
    key = row["sample_id"]
    record = human[key]
    fname = record["image"]
    assert fname == key + ".jpg" and Path(fname).name == fname
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{fname}"
    path = DIR/fname
    expected = hashes["data/"+fname]
    for trial in range(4):
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            break
        try:
            r = requests.get(url,timeout=(10,40))
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != expected:
                continue
            path.write_bytes(r.content)
            break
        except requests.RequestException as exc:
            print(key, type(exc).__name__, flush=True)
    else:
        raise IOError(key)
    with Image.open(path) as im:
        im.load()
        assert im.size == (int(row["width"]),int(row["height"]))
        orientation = im.getexif().get(274,1)
    return dict(**row,question=record["question"].replace("<image>","").strip(),
                answer=record["answer"].strip(),bbox=record["final_bboxes_pixels"][0],
                sha256=expected,orientation=orientation)


if __name__ == "__main__":
    res = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true",timeout=40)
    res.raise_for_status()
    assert res.json()["sha"] == revision
    hashes = {f["rfilename"]: f["lfs"]["sha256"] for f in res.json()["siblings"] if "lfs" in f}
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(get_image,selected))
    assert len({r["sha256"] for r in rows}) == len(rows)
    (DIR/"tasks.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    print(len(rows),"images validated",set(str(r["orientation"]) for r in rows),sum(p.stat().st_size for p in DIR.glob("*.jpg")))
