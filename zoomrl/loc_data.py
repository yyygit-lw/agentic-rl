"""Fresh rank questions with private year annotations. Use only V2 train and dev."""
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from zipfile import ZipFile

from PIL import Image

from . import mix_policy as mp
from .mix_index import ARCH, TR, check
from .mix_tasks import RANK, bars, clean, ink, parse_table, ranked
from .vp_data import qkey

DATA = Path("data/public-cache/loc-v1")
RUN = Path("runs/loc-v1")
SEED = 20261220
PER_RANK = 256
N = 8 * PER_RANK
TEMPLATES = ("Which year has the {} value?", "Which year ranks {} by value on this chart?",
             "Give the year associated with the {} figure.")
FIELDS = ("sample_id", "source", "sha", "preview", "question")


def geometry(anchors, axis, i, size):
    centers = [(b[axis]+b[axis+2])/2 for b in anchors]
    assert all(y > x for x, y in zip(centers, centers[1:]))
    spacing = min(abs(c-centers[i]) for j, c in enumerate(centers) if j != i)
    return dict(target=anchors[i], axis=axis, centers=centers, index=i,
                spacing=spacing, edge=i in (0, len(anchors)-1), size=list(size))


def inspect(z, name):
    d = json.loads(z.read(TR+"annotations/"+name+".json"))
    table = parse_table(z.read(TR+"tables/"+name+".csv"))
    with Image.open(mp.ROOT/"sources"/(name+".png")) as f:
        im = f.convert("RGB")
    vals, sizes, anchors = bars(im, d, table)
    return im, vals, sizes, anchors, int(d["type"] != "v_bar"), list(map(clean, d["models"][0]["x"]))


def write_locked(name, value):
    f = DATA/name
    if f.exists():
        assert mp.load(f) == value, f
    else:
        mp.replace(f, value)


def build():
    assert __debug__
    mp.inputs("private/train", "private/dev", "sources", "rl", "private/native_train")
    check(ARCH)
    sft = mp.read(mp.ROOT/"private/train.jsonl")
    records = {t["source"]: t for t in mp.read(mp.ROOT/"sources.jsonl") if t["split"]=="train"}
    known = {(t["source"], qkey(t["question"])) for t in sft}
    native = mp.tasks("rl")
    native_q = {(t["source"], qkey(t["question"])) for t in native}
    assert not known & native_q
    rng = Random(SEED)
    old = defaultdict(set)
    for t in sft:
        if t["op"] == "rank_label" and t["group"] == "digits":
            old[t["source"]].add(t["support"]["rank"])
    pools = defaultdict(list)
    dev_geo = {}
    with ZipFile(ARCH) as z:
        for name in sorted(old):
            source = records[name]
            assert source["family"] == "single"
            im, vals, sizes, anchors, axis, labels = inspect(z, name)
            for rank in RANK:
                if rank in old[name]:
                    continue
                i = ranked(vals, sizes, rank)
                if i is None or not re.fullmatch(r"(?:19|20)\d\d", labels[i]) or not ink(im, anchors[i]):
                    continue
                q = rng.choice(TEMPLATES).format(rank)
                if (name, qkey(q)) in known:  # avoid any same-image prompt collision
                    continue
                if (name, qkey(q)) in native_q:
                    continue
                pools[rank].append(dict(source=name, sample_id="loc_"+name, sha=source["sha256"],
                    preview=source["preview"], question=q, answer=labels[i], group="digits", pair=None,
                    op="rank_label", rank=rank, geo=geometry(anchors, axis, i, im.size)))
            im.close()
        for t in mp.read(mp.ROOT/"private/dev.jsonl"):
            if t["op"] != "rank_label" or t["group"] != "digits":
                continue
            assert t["source"] not in records
            im, vals, sizes, anchors, axis, labels = inspect(z, t["source"])
            i = ranked(vals, sizes, t["support"]["rank"])
            assert labels[i] == t["answer"] and anchors[i] == t["targets"][0]
            dev_geo[t["id"]] = geometry(anchors, axis, i, im.size)
            im.close()
    assert len(dev_geo) == 273
    seen, selected = set(), {}
    for rank in sorted(RANK, key=lambda k: len(pools[k])):
        usable = [t for t in pools[rank] if t["source"] not in seen]
        selected[rank] = rng.sample(usable, PER_RANK)
        seen.update(t["source"] for t in selected[rank])
    originals = rng.sample([t for t in native if t["source"] not in seen], N//2)
    train = []
    for i in range(PER_RANK):
        group = [selected[k][i] for k in RANK] + originals[4*i:4*i+4]
        rng.shuffle(group)
        train.extend(group)
    assert len(train) == len({t["source"] for t in train}) == len({t["sample_id"] for t in train}) == N
    assert not any((t["source"], qkey(t["question"])) in known for t in train)
    assert all(t["source"] in records for t in train)
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_locked("prompts.json", [{k:t[k] for k in FIELDS} for t in train])
    write_locked("private.json", {t["sample_id"]:{k:v for k,v in t.items() if k not in FIELDS} for t in train})
    write_locked("dev_geo.json", dev_geo)
    meta = dict(seed=SEED, n=N, images=len(train), source=mp.MANIFEST,
                files={f:mp.file_sha(DATA/f) for f in ("prompts.json","private.json","dev_geo.json")},
                native=len(originals), rank=dict(Counter(t["rank"] for t in train if "geo" in t)),
                native_types=dict(Counter(t["group"] for t in originals)),
                interior=sum(not t["geo"]["edge"] for t in train if "geo" in t),
                validation=len(dev_geo), candidates={r:len(pools[r]) for r in RANK})
    write_locked("manifest.json", meta)
    print(meta)


def dataset():
    meta = mp.load(DATA/"manifest.json")
    assert meta["source"]==mp.MANIFEST and meta["n"]==N
    for name,digest in meta["files"].items():
        assert mp.file_sha(DATA/name)==digest
    inputs, gold = mp.load(DATA/"prompts.json"), mp.load(DATA/"private.json")
    assert len(inputs)==len(gold)==len({t["source"] for t in inputs})==N
    assert all(set(t)==set(FIELDS) for t in inputs)
    items = [dict(t, **gold[t["sample_id"]]) for t in inputs]
    for i in range(0,N,8):
        assert {t["rank"] for t in items[i:i+8] if "geo" in t} == set(RANK)
    return items


if __name__ == "__main__":
    os.umask(0o077)
    build()
