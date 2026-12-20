"""Public training-data feasibility checks. No test answers or full image sets are read."""
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
import requests
from PIL import Image

SOURCES = {
    "visual": ("Mini-o3/VisualProbe_train", "5bab6af0c60cb9d8c2a39191407bbca2f2f94dd0", "train.json"),
    "human": ("YXNiu/Human-Search-Traces", "83e66658ed91107641ba6ebf4b087e1951d2ac01", "data/train_search_traces.jsonl"),
    "zoom": ("inclusionAI/ZoomGain-RL-Data", "1c37933a47b417f05a95c8fe2c8a1ea02d71f3b3", "train.parquet"),
}
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "public-cache"
CACHE.mkdir(parents=True, exist_ok=True)


def url(key, filename):
    repo, revision, _ = SOURCES[key]
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}"


def fetch(key):
    _, revision, filename = SOURCES[key]
    path = CACHE / (revision+"-"+Path(filename).name)
    if not path.exists():
        r = requests.get(url(key, filename), timeout=45)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path.read_bytes()


def inspect_image(record):
    name = record["image"]
    assert Path(name).name == name and name.endswith(".jpg")
    with requests.get(url("visual", "data/"+name), stream=True, timeout=25) as r:
        r.raise_for_status()
        payload = bytearray()
        for chunk in r.iter_content(256*1024):
            payload.extend(chunk)
            if len(payload) > 24*1024*1024:
                raise ValueError("unexpected JPEG size")
    with Image.open(io.BytesIO(payload)) as img:
        img.load()
        w, h = img.size
        x1, y1, x2, y2 = record["final_bboxes_pixels"][0]
        valid = 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        single = valid and int(x1*3/w) == int((x2-1)*3/w) and int(y1*3/h) == int((y2-1)*3/h)
        return dict(id=record["sample_id"], width=w, height=h, valid=valid, one_grid_cell=single,
                    bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())


def main():
    with ThreadPoolExecutor(3) as pool:
        files = dict(zip(SOURCES, pool.map(fetch, SOURCES)))
    visual = json.loads(files["visual"])
    lookup = {r["doc_id"]: r for r in visual}
    human = [json.loads(line) for line in files["human"].splitlines()]
    matches = [r for r in human if r["sample_id"] in lookup]
    aligned = [r for r in matches if Path(lookup[r["sample_id"]]["images"][0]).name == r["image"]]
    qa = [r for r in aligned if r["answer"].strip() == lookup[r["sample_id"]]["solution"].strip()
          and r["question"].strip() == lookup[r["sample_id"]]["problem"].strip()]
    single = [r for r in qa if len(r["final_bboxes_pixels"]) == 1]
    stats = dict(sources=SOURCES,sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()},
        visual_rows=len(visual),visual_ids=len(lookup),visual_paths=len({r["images"][0] for r in visual}),
        sessions=len(human),matched_ids=len(matches),matched_filename=len(aligned),
        matched_question_answer=len(qa),box_counts=dict(Counter(len(r["final_bboxes_pixels"]) for r in qa)),
        single_box_ids=len({r["sample_id"] for r in single}),
        single_box_decimal_answers=sum(r["answer"].strip().isdecimal() for r in single))
    zoom = pq.read_table(io.BytesIO(files["zoom"])).to_pylist()
    scoring = [json.loads(z["extra_info"]["zoomgain_scoring_row_json"]) for z in zoom]
    boxes = [json.loads(z["extra_info"]["bbox_json"] or "null") for z in zoom]
    stats["zoomgain"] = dict(rows=len(zoom),unique_paths=len({z["images"][0] for z in zoom}),
        answer_formats=dict(Counter(z["answer_format"] for z in scoring)),
        categories=dict(Counter(z["question_type"] for z in scoring)),
        metrics=dict(Counter(z["scoring"]["metric"] for z in scoring)),
        four_coordinates=sum(isinstance(b,list) and len(b)==4 for b in boxes))
    print(json.dumps(stats),flush=True)
    chosen = Random(20261215).sample(single, min(len(single),8))
    with ThreadPoolExecutor(4) as pool:
        stats["image_checks"] = list(pool.map(inspect_image, chosen))
    (ROOT/"reports/public-data-check.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats["image_checks"])


if __name__ == "__main__":
    main()
