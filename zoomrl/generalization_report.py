"""Reconstruct every trajectory and calculate paired effects on the locked panels."""
from collections import Counter
from pathlib import Path
from . import chart_grpo, generalization as g
from .chart_report import verify
from .rl_metrics import csvout
from .sft_base_report import cluster_pair, hits
from .sft_io import ROOT, file_sha, read
from .sft_build import Guard

DEST = Path("reports/generalization")
FRESH_SHA = "74d5fa8dfaac0902e1576bf04a663cf3aa236fe82a859bb2dcde56aa3cf6dc94"
LOCK_SHA = "f756315fdc90938dc74b558ebe9877bf860507cd3501360fcd63649a390b2e3e"
ARMS = [m+"_"+a for m in g.MODELS for a in ("preview","greedy")] + ["grpo_once"]
PAIRS = [
    ("grpo_greedy","sft_greedy"), ("grpo_greedy","base_greedy"), ("sft_greedy","base_greedy"),
    ("grpo_preview","sft_preview"), ("grpo_preview","base_preview"), ("sft_preview","base_preview"),
    ("grpo_greedy","grpo_once"), ("grpo_once","grpo_preview"),
    *[(m+"_greedy",m+"_preview") for m in g.MODELS]
]

def isolated(sets):
    manifest = g.load(ROOT/"manifest.json")
    assert file_sha(g.FRESH) == FRESH_SHA and len(sets["fresh"]) == 544
    for name,digest in manifest["sha256"].items():
        assert file_sha(ROOT/(name+".jsonl")) == digest
    seen = Guard()
    for part in g.cq.data().values():
        for row in part:
            assert not seen.seen(row)
            seen.add(row)
    for s in read(ROOT/"sources.jsonl"):
        assert not seen.seen(s)
        seen.add(s)
    for t in sets["fresh"]:
        assert not seen.seen(t)
        assert t["group"] == g.cq.choose(t["question"],t["answer"])
        seen.add(t)
    ev = read(ROOT/"evidence.jsonl")
    gold = {t["id"]: t for t in ev if t["split"]=="test"}
    assert len(gold)==len(sets["heldout"])
    train = [t for t in ev if t["split"]=="train"]
    trained_charts = {e["source"] for e in train}
    rl = chart_grpo.dataset("train")
    assert len(train)==15445 and len(rl)==3176
    assert {t["source"] for t in rl} <= trained_charts
    assert not trained_charts.intersection(t["source"] for t in sets["heldout"])
    return gold, {t["question"] for t in train+rl}, {(t["question"],t["answer"]) for t in train+rl}

def match_prefix(opened, capped):
    assert opened["id"] == capped["id"]
    assert opened["turns"][0] == capped["turns"][0]
    assert opened["calls"][:1] == capped["calls"]
    assert all(151657 not in turn["token_ids"] for turn in capped["turns"][1:])
    if not opened["calls"]:
        assert opened==capped

def check():
    assert __debug__
    sets = g.datasets()
    lock = g.OUT/"protocol.json"
    assert file_sha(lock) == LOCK_SHA and g.load(lock)["spec"]==g.config()
    gold, questions, qa = isolated(sets)
    panels = {}
    for name, tasks in sets.items():
        predictions = {}
        for key in ARMS:
            m,arm = key.split("_")
            d = g.load(g.OUT/f"{name}-{m}-{arm}.json")
            assert d["key"] == dict(lock=LOCK_SHA, split=name, model=m, arm=arm)
            assert d["info"] == g.report(d["rows"]) and len(d["rows"])==len(tasks)
            predictions[key] = d["rows"]
        rows = []
        for i,t in enumerate(tasks):
            sid = t["sample_id"]
            if name=="heldout":
                q = gold[sid]
                assert all(t[k]==q[k] for k in ("source","question","answer"))
                assert (q["op"]=="count")== (t["group"]=="count")
            else:
                q = dict(id=sid,source=sid,op=t["group"],question=t["question"],answer=t["answer"])
            e = dict(panel=name, q=q, task=t, seen_text=t["question"] in questions,
                     seen_qa=(t["question"],t["answer"]) in qa)
            pair = g.prepare(name,t)
            try:
                for key in ARMS:
                    r = e[key] = predictions[key][i]
                    assert r["draw"] is None and not any(v.get("scripted") for v in r["turns"])
                    verify(t,r,pair,True,"preview" if key.endswith("preview") else "greedy")
                match_prefix(e["grpo_greedy"],e["grpo_once"])
            finally:
                for im in pair:
                    im.close()
            rows.append(e)
        panels[name] = rows
        print("VERIFIED",name,len(rows),len(ARMS)*len(rows),flush=True)
    for mode,old in [("greedy","base-open-test-greedy"),("preview","base-one-test-preview")]:
        prev = g.load(g.cq.OUT/"eval"/(old+".json"))["rows"]
        new = [e["base_"+mode] for e in panels["legacy"]]
        assert [t["id"] for t in prev]==[t["id"] for t in new]
        print("legacy baseline",mode,"changed answers",sum(a["pred"]!=b["pred"] for a,b in zip(new,prev)))
    return panels

def subsets(name, rows):
    yield "all",rows
    if name=="heldout":
        for k in ("count","read","sum","difference"):
            yield k,[e for e in rows if e["q"]["op"]==k]
        for i in (0,1,2):
            yield "ref"+str(i),[e for e in rows if len(e["q"]["boxes"])==i]
        for flag,tag in [(False,"unseen_text"),(True,"seen_text")]:
            yield tag,[e for e in rows if e["seen_text"]==flag]
            yield "arithmetic_"+tag,[e for e in rows if e["seen_text"]==flag and e["q"]["op"] in ("sum","difference")]
    else:
        for k in ("digits","count","word","color"):
            yield k,[e for e in rows if e["task"]["group"]==k]
        for i,tag in enumerate(("human","machine")):
            yield tag,[e for e in rows if e["task"]["origin"]==i]
        for values,tag in [(("digits","count"),"number_and_count"),(("word","color"),"word_and_color")]:
            yield tag,[e for e in rows if e["task"]["group"] in values]
    yield "grpo_multi",[e for e in rows if len(e["grpo_greedy"]["calls"])>1]

def transitions(rows):
    pairs = Counter((len(e["sft_greedy"]["calls"]),len(e["grpo_greedy"]["calls"])) for e in rows)
    for a,b in sorted(pairs):
        group = [e for e in rows if (len(e["sft_greedy"]["calls"]),len(e["grpo_greedy"]["calls"]))==(a,b)]
        x = [e["sft_greedy"]["correct"] for e in group]
        y = [e["grpo_greedy"]["correct"] for e in group]
        yield dict(before=a,after=b,n=len(group),sft=sum(x),grpo=sum(y),
                   win=sum(j and not i for i,j in zip(x,y)),loss=sum(i and not j for i,j in zip(x,y)))

def length_check(rows):
    """Descriptive dev/test comparison, using the same locked checkpoints and answer rule."""
    dev = {t["id"]: t for t in read(ROOT/"evidence.jsonl") if t["split"]=="dev"}
    assert len(dev)==888
    paths = [Path("runs/sft-base-dev/greedy.json"),Path("runs/sft-v1/eval/greedy.json"),
             Path("runs/chart-grpo-v1/policy/s0397/greedy.json")]
    sets = [g.load(p)["rows"] for p in paths]
    assert [sum(r["correct"] for r in ds) for ds in sets]==[207,688,716]
    devrows = []
    for batch in zip(*sets,strict=True):
        assert len({r["id"] for r in batch})==1
        e = dict(q=dev[batch[0]["id"]])
        for key,r in zip(g.MODELS,batch):
            e[key+"_greedy"]=r
        devrows.append(e)
    table = []
    for split,items in [("dev",devrows),("test",rows)]:
        for size in range(1,5):
            sub = [e for e in items if min(4,len(e["q"]["answer"]))==size]
            table.append(dict(split=split,answer_digits=str(size) if size<4 else "4+",n=len(sub),
                              **{m:sum(e[m+"_greedy"]["correct"] for e in sub) for m in g.MODELS}))
    return table

def once_diagnostic(name,rows):
    """Upper bound on the once arm if all malformed answers were repaired."""
    for label,group in [("all",rows),("repeated",[e for e in rows if len(e["grpo_greedy"]["calls"])>1]),
                        ("not_repeated",[e for e in rows if len(e["grpo_greedy"]["calls"])<=1])]:
        x = [e["grpo_once"] for e in group]
        y = [e["grpo_greedy"] for e in group]
        assert all(not r["correct"] for r in x if r["reason"]!="answer")
        bad = Counter(r["reason"] for r in x if r["reason"]!="answer")
        delta = sum(r["correct"] for r in y)-sum(r["correct"] for r in x)
        yield dict(panel=name,subset=label,n=len(x),once=sum(r["correct"] for r in x),
                   free=sum(r["correct"] for r in y),net=delta,invalid_once=sum(bad.values()),
                   truncated_once=bad["truncated"],invalid_free=sum(r["reason"]!="answer" for r in y),
                   lower_net_if_once_invalid_repaired=delta-sum(bad.values()))

def tabulate(panels):
    scores, effects, movement, details = [], [], [], []
    for name,rows in panels.items():
        movement.extend(dict(panel=name,**entry) for entry in transitions(rows))
        for group,items in subsets(name,rows):
            if not items:
                continue
            for key in ARMS:
                rr = [e[key] for e in items]
                info = g.report(rr)
                extra = {}
                if name=="heldout":
                    targets = [e for e in items if e["q"]["points"]]
                    extra["target_questions"] = len(targets)
                    extra["all_targets_in_crops"] = sum((hits(dict(q=e["q"],greedy=e[key])) or [0])[-1]
                                                       ==len(e["q"]["points"]) for e in targets)
                invalid = sum(r["reason"]!="answer" and r["pred"] is None for r in rr)
                assert invalid==info["invalid"]
                scores.append(dict(panel=name,subset=group,policy=key,**info,
                    accuracy_pct=round(100*info["ok"]/len(rr),3),
                    numeric_predictions=sum((r["pred"] or "").isdecimal() for r in rr),**extra))
            selected = PAIRS if group=="all" else [PAIRS[0],PAIRS[1],PAIRS[6]]
            if group=="grpo_multi":
                selected = [PAIRS[6]]
            for new,old in selected:
                effects.append(dict(panel=name,subset=group,**cluster_pair(items,new,old)))
        for e in rows:
            q = e["q"]
            d = dict(panel=name,id=q["id"],source=q["source"],group=q["op"],origin=e["task"].get("origin"),
                     text_seen=e["seen_text"],qa_seen=e["seen_qa"],answer=q["answer"])
            for k in ARMS:
                r = e[k]
                d.update({k+"_prediction":r["pred"],k+"_correct":int(r["correct"]),k+"_calls":len(r["calls"]),
                          k+"_reason":r["reason"]})
            details.append(d)
    for file,table in [("scores",scores),("effects",effects),("calls",movement),("paired",details),
                       ("once",[r for k,v in panels.items() for r in once_diagnostic(k,v)]),
                       ("length",length_check(panels["heldout"]))]:
        csvout(DEST/(file+".csv"),table)
    return scores,effects

if __name__=="__main__":
    DEST.mkdir(exist_ok=True,parents=True)
    panels = check()
    scores, effects = tabulate(panels)
    for r in scores:
        if r["subset"]=="all":
            print(r["panel"],r["policy"],r["ok"],r["n"],r["total"],r["multi"],r["invalid"])
    for v in effects:
        if v["subset"]=="all" and v["new"]=="grpo_greedy":
            print(v)
