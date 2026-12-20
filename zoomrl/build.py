"""Generate a split and verify the actual saved pixels before accepting it."""
import argparse
import json
from collections import Counter
from pathlib import Path

import PIL
from PIL import Image, features

from .scenes import CELL, FONT, ITEMS, SIDE, SPLITS, digest, make_scene, plan, render


def audit(folder):
    rows = [json.loads(line) for line in (folder/"tasks.jsonl").read_text().splitlines()]
    split = rows[0]["split"]
    if len(rows) != SPLITS[split]:
        raise ValueError("Incomplete split")
    seen = {key: set() for key in ("scene_id", "seed", "image_sha256", "preview_sha256")}
    for row in rows:
        p = row["render_params"]
        r, c = row["target_cell"]
        target = (r-1)*3 + c-1
        checks = [
            row["split"] == split, 1 <= r <= 3, 1 <= c <= 3,
            sorted(p["labels"]) == sorted(ITEMS), len(set(p["numbers"])) == 9,
            len(p["numbers"]) == len(p["font_sizes"]) == 9,
            all(len(s) == 3 and s.isascii() and s.isdigit() for s in p["numbers"]),
            row["answer"] == p["numbers"][target],
            row["question"] == p["labels"][target] + "所在标牌的三位编号是多少？",
            (p["font_sizes"][target] < 40) == (row["difficulty"] == "hard"),
            sum(s < 40 for s in p["font_sizes"]) in (4, 5),
        ]
        if not all(checks):
            raise ValueError(row["scene_id"])
        for key, values in seen.items():
            if row[key] in values:
                raise ValueError(f"Duplicate {key}")
            values.add(row[key])
        for prefix, size in (("image", SIDE), ("preview", p["preview_size"])):
            with Image.open(folder/row[prefix + "_ref"]) as image:
                if image.size != (size, size) or digest(image.tobytes()) != row[prefix + "_sha256"]:
                    raise ValueError(f"File mismatch in {row['scene_id']}")
    summary = {}
    for level in ("easy", "hard", "all"):
        group = [s for s in rows if level == "all" or s["difficulty"] == level]
        if len(group) != len(rows) // (1 if level == "all" else 2):
            raise ValueError("Difficulty imbalance")
        cells = Counter("".join(map(str, s["target_cell"])) for s in group)
        attrs = Counter(s["question"].split("所在")[0] for s in group)
        for counts in (cells, attrs):
            if len(counts) != 9 or max(counts.values())-min(counts.values()) > 1:
                raise ValueError("Unbalanced split")
        summary[level] = dict(count=len(group), target_cells=dict(sorted(cells.items())),
                              attributes=dict(sorted(attrs.items())),
                              leading_zero=sum(s["answer"][0] == "0" for s in group))
    return summary


def build(folder, split="pilot", seed=20261215, preview=384):
    if preview % 32 or not 288 <= preview <= 448:
        raise ValueError("Use multiples of 32 between 288 and 448")
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("original", "preview"):
        (folder/name).mkdir()
    with (folder/"tasks.jsonl").open("w", encoding="utf-8") as f:
        for job in plan(split, seed):
            row = make_scene(job, split, preview)
            full, small = render(row)
            for key, image in (("image", full), ("preview", small)):
                image.save(folder/row[key+"_ref"])
                row[key+"_sha256"] = digest(image.tobytes())
            print(json.dumps(row, ensure_ascii=False), file=f)
    summary = audit(folder)
    meta = dict(split=split, seed=seed, preview=preview, cell=CELL,
                font=FONT.name, font_sha256=digest(FONT.read_bytes()),
                pillow=PIL.__version__, freetype=features.version("freetype2"),
                tasks_sha256=digest((folder/"tasks.jsonl").read_bytes()), audit=summary)
    (folder/"manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="pilot")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--preview", type=int, default=384)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2, ensure_ascii=False))
