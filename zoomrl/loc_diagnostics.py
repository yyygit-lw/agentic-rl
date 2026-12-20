"""Offline mechanism checks. Re-use saved trajectories, no sampling or weight changes."""
import argparse
from collections import Counter
from copy import deepcopy
from math import isclose
from statistics import mean, median

from .loc_data import RUN, dataset
from .loc_report import DEST, PAIRS, read_panels
from .loc_train import STEPS, SEED, batch_stats, first_check, settings
from .loc_reward import ARMS, mp, price
from .rl_metrics import csvout


def check_replay(saved, rows, source):
    """Only derived C scores may differ by floating point roundoff across platforms."""
    for actual, ref in zip(saved, rows, strict=True):
        assert actual.keys() == ref.keys()
        for key, val in actual.items():
            expected = ref[key]
            if val == expected:
                continue
            assert source == "C" and key in {"loc_bonus","reward","mean","std","adv","denominator"}, key
            assert isclose(val,expected,rel_tol=0,abs_tol=1e-15), (key, val, expected)
            assert (val>0, val<0) == (expected>0, expected<0), key


def reprice(items, rows, source):
    """At fixed actions, which year questions would supply any within-group signal?"""
    values = [dict() for _ in items]
    for arm in ARMS:
        saved = deepcopy(rows)
        price(arm, items, saved)
        if arm == source:
            check_replay(saved, rows, source)
            saved = rows
        for task, result, group in zip(items, values, mp.groups(saved), strict=True):
            if "geo" not in task:
                assert all(r["loc_bonus"] == 0 for r in group)
                continue
            result[arm] = tuple(r["adv"] for r in group)
    for v, g in zip(values, mp.groups(rows), strict=True):
        if v:
            yield v, sum(r["correct"] for r in g)


def summarize_signals(source, groups):
    out = []
    for arm in ARMS:
        extra = [(v, n) for v, n in groups if any(v[arm]) and not any(v["A"])]
        magnitude = [abs(a) for v, _ in groups for a in v[arm]]
        out.append(dict(source=source, scoring=arm, year_questions=len(groups),
                        active=sum(any(v[arm]) for v, _ in groups),
                        lost=sum(not any(v[arm]) and any(v["A"]) for v, _ in groups),
                        extra=len(extra), extra_all_correct=sum(n == mp.G for _, n in extra),
                        extra_all_wrong=sum(n == 0 for _, n in extra),
                        mean_abs_adv=mean(magnitude),
                        extra_mean_abs_adv=mean([abs(a) for v, _ in extra for a in v[arm]] or [0.])))
    return out


def credit(rows, base=None):
    """Measured advantage on answer tokens, not a claim about parameter movement."""
    good = [r for r in rows if r["correct"]]
    wrong = [r for r in rows if not r["correct"] and r["reason"] == "answer"]
    wrong_pos = [r for r in wrong if r["adv"] > 0]
    data = dict(draws=len(rows), valid_wrong=len(wrong), positive=sum(r["adv"]>0 for r in rows),
                positive_wrong=len(wrong_pos), negative_correct=sum(r["adv"]<0 for r in good),
                positive_sum=sum(max(0,r["adv"]) for r in rows),
                positive_wrong_sum=sum(r["adv"] for r in wrong_pos),
                negative_correct_abs_sum=sum(max(0,-r["adv"]) for r in good),
                positive_wrong_zoom=sum(bool(r["calls"]) for r in wrong_pos))
    if base is not None:
        pairs = list(zip(rows, base, strict=True))
        assert all((r["id"],r["draw"])==(b["id"],b["draw"]) for r,b in pairs)
        data.update(wrong_positive_only_with_bonus=sum(
            not r["correct"] and r["reason"]=="answer" and r["adv"]>0 and b["adv"]<=0 for r,b in pairs),
            correct_negative_only_with_bonus=sum(
            r["correct"] and r["adv"]<0 and b["adv"]>=0 for r,b in pairs))
    return data


def training_credit(source):
    totals = Counter()
    annotated = {t["sample_id"] for t in dataset() if "geo" in t}
    for step in range(1,STEPS+1):
        doc = mp.load(RUN/source/f"batch-{step:04d}.json")
        rows = [r for r in doc["rows"] if r["id"] in annotated]
        base = deepcopy(rows)
        mp.priced(base)
        totals.update(credit(rows, base))
        totals["all_active_trajectories"] += doc["grad"]["active_trajectories"]
        totals["all_tokens"] += doc["grad"]["supervised_tokens"]
        totals["all_batch_seconds"] += doc["seconds"]
    assert totals["draws"] == STEPS * mp.BA * mp.G // 2
    return dict(source=source, **totals)


def signals(source, verify=False):
    items = dataset()
    path = RUN / source
    tag = mp.file_sha(path/"protocol.json")
    assert mp.load(path/"protocol.json")["config"] == dict(**settings(), arm=source)
    _, last = mp.restore(path, tag)
    complete = mp.load(path/"complete.json")
    assert last["step"] == STEPS and all(complete[k] == v for k,v in last.items())
    groups = []
    updates = 0
    for step in range(1, STEPS+1):
        batch = items[(step-1)*mp.BA:step*mp.BA]
        doc = mp.load(path/f"batch-{step:04d}.json")
        assert doc["protocol"] == tag and doc["step"] == step and doc["seed"] == SEED+step
        rows = doc["rows"]
        if step == 1:
            first_check(source, rows)
        assert batch_stats(batch, rows) == doc["stats"]
        assert doc["grad"]["updated"] == bool(doc["stats"]["active"])
        assert doc["grad"]["supervised_tokens"] == sum(r["length"] for r in rows if r["adv"])
        updates += int(doc["grad"]["updated"])
        groups.extend(reprice(batch, rows, source))
        if verify:
            with mp.views(batch) as images:
                for t,pair,g in zip(batch,images,mp.groups(rows),strict=True):
                    for r in g:
                        mp.verify(t,r,pair,True,"box")
    assert len(groups) == len(items)//2 and updates == complete["updates"]
    return summarize_signals(source, groups)


def outcomes(entries, name, panel):
    rows = [e[name] for e in entries]
    confusion = Counter((r["hit"], r["correct"]) for r in rows)
    distance = [r["offset"]/e["geo"]["spacing"] for e,r in zip(entries,rows,strict=True)
                if r["offset"] is not None]
    return dict(panel=panel, model=name, questions=len(entries),
                both=confusion[True,True], hit_wrong=confusion[True,False],
                miss_correct=confusion[False,True], neither=confusion[False,False],
                covered_but_off=sum(r["full"] and not r["hit"] for r in rows),
                crops=len(distance), median_spacing=median(distance) if distance else None,
                mean_spacing=mean(distance) if distance else None,
                over_12pct=sum(r["area"]>.12 for r in rows))


def flips(entries, new, old, panel):
    def change(e, metric):
        return int(e[new][metric])-int(e[old][metric])
    cells = Counter((change(e,"hit"), change(e,"correct")) for e in entries)
    return [dict(panel=panel, new=new, old=old, hit_delta=h, answer_delta=a, n=cells[h,a])
            for h in (-1,0,1) for a in (-1,0,1)]


def check_eval(panels, names):
    for panel in mp.PANELS:
        entries = panels[panel]
        for i in range(0,len(entries),mp.EVAL_BATCH):
            batch = entries[i:i+mp.EVAL_BATCH]
            with mp.views([e["q"] for e in batch]) as images:
                for e,pair in zip(batch,images,strict=True):
                    for model in names:
                        mp.verify(e["q"],e[model],pair,True,"greedy")
        print("Verified evaluation",panel,len(entries),names,flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=ARMS, help="Only print a single training run's signal counts")
    parser.add_argument("--verify", action="store_true", help="Also replay image actions and verify crop pixels")
    args = parser.parse_args()
    results = []
    for source in ([args.source] if args.source else ARMS):
        rows = signals(source,args.verify)
        for row in rows:
            print(row,flush=True)
        results.extend(rows)
    if args.source:
        return
    names = ["sft","grpo", *ARMS]
    panels = read_panels(names)
    if args.verify:
        check_eval(panels,names)
    splits = ("year","inner","outer")
    DEST.mkdir(exist_ok=True,parents=True)
    csvout(DEST/"signals.csv",results)
    csvout(DEST/"credit.csv",[training_credit(m) for m in ARMS])
    csvout(DEST/"localization.csv",[outcomes(panels[k],m,k) for k in splits for m in names])
    csvout(DEST/"flips.csv",[d for k in splits for new,old in PAIRS for d in flips(panels[k],new,old,k)])


if __name__ == "__main__":
    main()
