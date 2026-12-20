"""Outcome-only vs first-crop evidence rewards. Never used by the sampler."""
import math
import statistics

from . import mix_policy as mp

ARMS = ("A", "B", "C")
WEIGHT = 0.20
FREE_AREA = 0.12


def measure(geo, r):
    """First executed crop only. Credit on all prompts is evaluated unconditionally."""
    if not r["calls"]:
        return dict(coverage=0., area=0., centered=0., full=False, hit=False, offset=None)
    w,h = geo["size"]
    box = r["calls"][0]["rect"]
    x,y,X,Y = box
    assert 0 <= x < X <= w and 0 <= y < Y <= h
    a,i = geo["axis"], geo["index"]
    mid = (box[a] + box[a+2])/2
    ds = [abs(mid-c) for c in geo["centers"]]
    delta = ds[i]/geo["spacing"]
    coverage = mp.real.coverage(box, geo["target"])
    full = coverage == 1.
    hit = full and ds[i] == min(ds) and ds.count(ds[i]) == 1
    return dict(coverage=coverage, area=(X-x)*(Y-y)/(w*h), centered=math.exp(-2*delta**2),
                full=full, hit=hit, offset=ds[i])


def bonus(arm, geo, r):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "A" or geo is None or not r["calls"] or r["reason"] != "answer":
        return 0.
    m = measure(geo, r)
    # Prevent a full-frame crop from collecting the maximum coverage score.
    cover = m["coverage"] * min(1., FREE_AREA/m["area"])
    value = cover if arm=="B" else cover*(.5 + .5*m["centered"])
    return WEIGHT*value


def price(arm, items, rows):
    assert len(rows)==len(items)*mp.G
    mp.priced(rows)
    for task, group in zip(items,mp.groups(rows),strict=True):
        for r in group:
            assert task["sample_id"]==r["id"]
            r["loc_bonus"] = bonus(arm, task.get("geo"), r)
            r["reward"] += r["loc_bonus"]
        rewards=[r["reward"] for r in group]
        mu,sd=statistics.mean(rewards),statistics.stdev(rewards)
        den=max(sd,mp.FLOOR)+mp.EPS
        for r in group:
            r.update(mean=mu,std=sd,denominator=den,adv=(r["reward"]-mu)/den)
        assert abs(sum(r["adv"] for r in group))<1e-8
