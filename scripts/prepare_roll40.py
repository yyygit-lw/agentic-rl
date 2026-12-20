"""Draw a disjoint VisualProbe train sample, then verify and cache the original images."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from random import Random
from time import sleep

from PIL import Image
import requests

ROOT = Path(__file__).resolve().parents[1]
audit = json.loads((ROOT/"reports/public-data-check.json").read_text())


def read(key):
    _, revision, filename = audit["sources"][key]
    payload = (ROOT/"data/public-cache"/(revision+"-"+Path(filename).name)).read_bytes()
    if hashlib.sha256(payload).hexdigest() != audit["sha256"][key]:
        raise ValueError("Annotation version mismatch")
    return payload


CACHE = ROOT/"data/public-cache"
DEST = CACHE/"roll40"
SEED = 20261216
QUOTAS = {(k,d): n for k in ("digits","color") for d,n in (("easy",5),("medium",10),("hard",5))}
REPO, REV, _ = audit["sources"]["visual"]


def get_candidates():
    human = {}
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
        human[idx] = trace
        candidates.append(dict(sample_id=idx, group=kind, source_difficulty=status["difficulty_level"]))
    return human, candidates


def request(url, expected=None):
    for i in range(4):
        try:
            response = requests.get(url, timeout=(10,45))
            response.raise_for_status()
            if expected and hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError("Image hash mismatch")
            return response.content
        except (requests.RequestException, ValueError) as exc:
            if i == 3:
                raise RuntimeError(f"Failed to fetch {url}") from exc
            sleep(2**i)


def dhash(im):
    # 64 adjacent horizontal comparisons on the luminance thumbnail.
    pixels = list(im.resize((9,8), Image.Resampling.LANCZOS).convert("L").tobytes())
    return sum(int(pixels[i] > pixels[i+1]) << (i-i//9) for i in range(72) if i%9 < 8)


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    human, candidates = get_candidates()
    old = [json.loads(l) for l in (CACHE/"real80/tasks.jsonl").read_text().splitlines()]
    used = {r["sample_id"] for r in old}
    assert len(used) == 80
    assert used == {r["sample_id"] for r in csv.DictReader((ROOT/"reports/visualprobe-pilot-ids.csv").open())}
    seen = {r["sha256"] for r in old}
    meta = DEST.parent/(REV+"-files.json")
    if not meta.exists():
        meta.write_bytes(request(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}?blobs=true"))
    listing = json.loads(meta.read_bytes())
    assert listing["sha"] == REV
    hashes = {f["rfilename"]: f["lfs"]["sha256"] for f in listing["siblings"] if "lfs" in f}
    rng = Random(SEED)
    queue = {k:[] for k in QUOTAS}
    for row in candidates:
        idx = row["sample_id"]
        if idx not in used and hashes[f"data/{idx}.jpg"] not in seen:
            queue[row["group"],row["source_difficulty"]].append(row)
    for pool in queue.values():
        rng.shuffle(pool)
    print("available", {k:len(v) for k,v in queue.items()},flush=True)

    def fetch(row):
        key = row["sample_id"]
        trace = human[key]
        fname = trace["image"]
        assert fname == key+".jpg" and Path(fname).name == fname
        path = DEST/fname
        sha = hashes["data/"+fname]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            path.write_bytes(request(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/{fname}", sha))
        with Image.open(path) as im:
            w,h = im.size
            orientation = im.getexif().get(274,1)
            signature = dhash(im)
        box = trace["final_bboxes_pixels"][0]
        x,y,X,Y = box
        if orientation != 1 or not (0 <= x < X <= w and 0 <= y < Y <= h):
            return None, signature
        inside = 3*x//w == 3*(X-1)//w and 3*y//h == 3*(Y-1)//h
        return dict(**row,width=str(w),height=str(h),status="contained" if inside else "crosses",
                    question=trace["question"].replace("<image>","").strip(),answer=trace["answer"].strip(),
                    bbox=box,sha256=sha,orientation=orientation), signature

    signatures = []
    rows, rejected, distances = [], [], []
    with ThreadPoolExecutor(5) as pool:
        needed = QUOTAS.copy()
        while sum(needed.values()):
            batch = [queue[k].pop() for k,n in needed.items() for _ in range(n)]
            results = pool.map(fetch,batch)
            if not signatures:
                for r in old:
                    path = CACHE/"real80"/(r["sample_id"]+".jpg")
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==r["sha256"]
                    with Image.open(path) as im:
                        signatures.append(dhash(im))
            for item,(row,sig) in zip(batch,results):
                dist = min(bin(sig^s).count("1") for s in signatures)
                if not row or row["sha256"] in seen or dist <= 5:
                    rejected.append(item["sample_id"])
                    continue
                signatures.append(sig)
                seen.add(row["sha256"])
                rows.append(row)
                distances.append(dist)
                needed[row["group"],row["source_difficulty"]] -= 1
    rng.shuffle(rows)
    assert len(rows)==len({r["sample_id"] for r in rows})==40
    assert Counter((r["group"],r["source_difficulty"]) for r in rows) == QUOTAS
    output = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    tasks = DEST/"tasks.jsonl"
    if tasks.exists() and tasks.read_bytes()!=output:
        raise RuntimeError("Refusing to replace a different sample")
    tasks.write_bytes(output)
    report = ROOT/"reports/roll40"
    report.mkdir(parents=True,exist_ok=True)
    with (report/"ids.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(candidates[0]),extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("validated",len(rows),"min_dhash_distance",min(distances),"rejected",rejected,
          "tasks_sha256",hashlib.sha256(output).hexdigest())


if __name__ == "__main__":
    main()
