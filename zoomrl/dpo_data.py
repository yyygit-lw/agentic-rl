"""Construct matched first-zoom preferences from the frozen training rollouts."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random
import os

from .chart_open import act
from .loc_data import dataset, RUN as SOURCE
from .loc_reward import ARMS, FREE_AREA, measure, mp
from .loc_train import settings, SEED as ROLLOUT_SEED, STEPS

DATA = Path("data/public-cache/zoom-dpo-v1")
RUN = Path("runs/zoom-dpo-v1")
SEED = 20261220
GAP = .25


def action(geo, r, arm, step):
    """Use only the first action at the common pre-tool state, never the answer."""
    if not r["calls"]:
        return None
    turn = r["turns"][0]
    c = r["calls"][0]
    assert act(turn,True) == ("zoom",c["args"])
    assert mp.real.rectangle("box",c["args"],*geo["size"]) == c["rect"]
    assert turn["generated"] == len(turn["token_ids"])
    info = measure(geo,r)
    if info["area"] > FREE_AREA:
        return None
    return dict(arm=arm, step=step, draw=r["draw"], rect=c["rect"], args=c["args"],
                tokens=turn["token_ids"], text=turn["text"], inputs=turn["input_tokens"],
                hit=info["hit"], full=info["full"], distance=info["offset"]/geo["spacing"])


def choose(actions):
    pos = [v for v in actions if v["hit"]]
    neg = [v for v in actions if not v["hit"] and v["distance"] >= .5]
    options = [(p,n) for p,n in product(pos,neg) if n["distance"]-p["distance"]>=GAP]
    if not options:
        return None
    # Prefer equal token counts, then most centered positive and nearest hard negative.
    return min(options,key=lambda x:(abs(len(x[0]["tokens"])-len(x[1]["tokens"])),
                  x[0]["distance"],x[1]["distance"],x[0]["rect"],x[1]["rect"]))


def build():
    cfg=settings()
    assert mp.load(SOURCE/"queue.json")["stage"]=="complete"
    train=dataset()
    labeled={t["sample_id"]:t for t in train if "geo" in t}
    sources={s["source"]:s for s in mp.read(mp.ROOT/"sources.jsonl") if s["split"]=="train"}
    assert len(labeled)==1024
    for t in labeled.values():
        assert sources[t["source"]]["sha256"]==t["sha"]
    candidates=defaultdict(dict)
    counts=Counter()
    for arm in ARMS:
        root=SOURCE/arm
        tag=mp.file_sha(root/"protocol.json")
        assert mp.load(root/"protocol.json")["config"]==dict(**cfg,arm=arm)
        end=mp.load(root/"complete.json")
        assert end["protocol"]==tag and end["step"]==STEPS
        for step in range(1,STEPS+1):
            d=mp.load(root/f"batch-{step:04d}.json")
            assert d["step"]==step and d["seed"]==ROLLOUT_SEED+step and d["protocol"]==tag
            batch=train[(step-1)*mp.BA:step*mp.BA]
            for t,group in zip(batch,mp.groups(d["rows"]),strict=True):
                if "geo" not in t:
                    continue
                q=t["sample_id"]
                for i,r in enumerate(group):
                    assert r["id"]==q and r["draw"]==i
                    counts["draws"]+=1
                    a=action(t["geo"],r,arm,step)
                    if a is not None:
                        counts["eligible"]+=1
                        candidates[q].setdefault(tuple(a["rect"]),a)
    pairs=[]
    for q,t in labeled.items():
        actions=list(candidates[q].values())
        counts["unique"]+=len(actions)
        pair=choose(actions)
        if pair is None:
            kind=("no_positive" if not any(a["hit"] for a in actions) else
                  "all_hit" if all(a["hit"] for a in actions) else "ambiguous")
            counts[kind]+=1
            continue
        p,n=pair
        assert p["inputs"]==n["inputs"] and p["tokens"]!=n["tokens"]
        counts["inner" if not t["geo"]["edge"] else "edge"]+=1
        counts["equal_length"]+=int(len(p["tokens"])==len(n["tokens"]))
        counts["rejected_full"]+=int(n["full"])
        counts[t["rank"]]+=1
        pairs.append(dict(id=q,chosen=p,rejected=n))
    Random(SEED).shuffle(pairs)
    assert len(pairs)==len({labeled[e["id"]]["source"] for e in pairs})>0
    DATA.mkdir(parents=True,exist_ok=True)
    out=DATA/"pairs.json"
    if out.exists():
        assert mp.load(out)==pairs
    else:
        mp.replace(out,pairs)
    meta=dict(seed=SEED,train=cfg["data"],source_plan=mp.file_sha(SOURCE/"protocol.json"),
              max_area=FREE_AREA,min_gap=GAP,n=len(pairs),summary=dict(counts),
              sha=mp.file_sha(out),code=mp.file_sha(Path(__file__)))
    if (DATA/"manifest.json").exists():
        assert mp.load(DATA/"manifest.json")==meta
    else:
        mp.replace(DATA/"manifest.json",meta)
    print(meta,mp.file_sha(DATA/"manifest.json"),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions required")
    os.umask(0o077)
    build()
