"""Fixed, inference-only comparison on unseen charts and ChartQA short answers."""
import gc
from io import BytesIO
from pathlib import Path
from random import Random
import time
from PIL import Image
from . import chart_data as cq, sft_baseline as sb, real
from .chart_open import begin, generate_open, rollout, LIMIT
from .chart_eval import load, report
from .rl_core import build, replace
from .sft_build import Guard, identity
from .sft_io import ROOT, file_sha, read
from .vp_data import canonical, save

OUT = Path("runs/generalization-v1")
FRESH = OUT / "fresh.jsonl"
TEST = "3b746078ffc4e749cd9bb28d78065e87aef87d95ebaac845ff4888c60ee41cee"
OLD = "8baf2fa96017a6d24d29f4f74e1c49fa9498be39844573f2d5ea41dc148bfb35"
MODELS = {
    "base": (None, real.REVISION),
    "sft": (Path("runs/sft-v1/s0966"), "4bc5c35e0b2ad0259e04e61c00740af6e252eb9bf263d5ab4e047ffc0fd3d062"),
    "grpo": (Path("runs/chart-grpo-v1/policy/s0397"), "9615dc73e2de7f3c17a9d560547907590b1deab57bacc1b244c66b3a87e07628"),
}
SETS = ("heldout", "fresh", "legacy")
BATCH = 12

def guard():
    g = Guard()
    for t in read(ROOT / "sources.jsonl"):
        g.add(t)
    for split in cq.data().values():
        for t in split:
            g.add(t)
    return g

def new_charts():
    """Same eligibility and random order as the 240, exhaust remaining unique test images."""
    import pyarrow.parquet as pq
    path = cq.ROOT / cq.SELECTED[-1]
    cq.check(path, path.name)
    prior = guard()
    choices = []
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        q = r["query"].strip()
        if len(r["label"]) != 1 or not q or "<|" in q or "<tool" in q:
            continue
        a = str(r["label"][0]).strip()
        kind = cq.choose(q, a)
        if kind:
            choices.append((i, q, a, kind, r))
    Random(cq.SEED + 2).shuffle(choices)
    folder = OUT / "images"
    folder.mkdir(exist_ok=True)
    rows = []
    for i, q, a, kind, r in choices:
        raw = r["image"]["bytes"]
        with Image.open(BytesIO(raw)) as im:
            w, h = im.size
            if max(w,h) < 512 or max(w,h) > 3*min(w,h) or im.getexif().get(274,1) != 1:
                continue
            info = identity(raw, im.convert("RGB"))
        if prior.seen(info):
            continue
        prior.add(info)
        key = f"cq_test_{i:05}"
        p = folder / (key + ".img")
        if p.exists():
            assert file_sha(p) == info["sha256"]
        else:
            p.write_bytes(raw)
        rows.append(dict(sample_id=key, question=q, answer=a, group=kind, width=w, height=h,
                         origin=r["human_or_machine"], row=i, **info))
    assert rows
    print("DATA", len(choices), len(rows), save(FRESH, rows), flush=True)

def heldout():
    assert file_sha(ROOT/"manifest.json") == sb.MANIFEST
    sha = load(ROOT/"manifest.json")["sha256"]
    assert file_sha(ROOT/"test.jsonl") == sha["test"] == TEST
    assert file_sha(ROOT/"sources.jsonl") == sha["sources"]
    sources = {s["source"]:s for s in read(ROOT/"sources.jsonl") if s["split"]=="test"}
    tasks = []
    for r in read(ROOT/"test.jsonl"):
        key = r["id"]
        src = key.rsplit("_",1)[0]
        m = r["messages"]
        view, prompt = m[0]["content"]
        q = prompt["text"].rsplit("\n",1)[-1]
        assert m[:1] == begin(view["image"],q,"greedy")
        assert m[-1]["role"] == "assistant" and m[-1]["content"].isdigit()
        group = "count" if q in ("How many bars are shown in the chart?", "Count the bars in the plot.",
                                  "How many categories are represented by bars?") else "digits"
        tasks.append(dict(sample_id=key, question=q, source=src, sha=sources[src]["sha256"],
                          preview=view["image"], group=group, answer=m[-1]["content"]))
    assert len(tasks) == 851 and len({t["source"] for t in tasks}) == len(sources) == 214
    return tasks

def datasets():
    assert file_sha(cq.OUT/"test.jsonl") == OLD
    sets = dict(heldout=heldout(), fresh=read(FRESH), legacy=cq.data()["test"])
    ids = [t["sample_id"] for s in sets.values() for t in s]
    assert len(set(ids)) == len(ids)
    return sets

def prepare(name, t):
    if name == "heldout":
        return sb.prepare(t)
    if name == "legacy":
        return cq.prepare(t)
    raw = (OUT/"images"/(t["sample_id"]+".img")).read_bytes()
    with Image.open(BytesIO(raw)) as im:
        full = im.convert("RGB")
    assert all(t[k] == v for k,v in identity(raw,full).items())
    return full, real.resize(full,384)

def config():
    files = "generalization sft_baseline sft_build sft_io chart_data chart_open chart_eval rl_core vp_calibrate real vp_data vp_verify pilot"
    weights = {}
    for model, (path,digest) in MODELS.items():
        if path:
            assert file_sha(path/"adapter_model.safetensors") == digest
        weights[model] = [digest, file_sha(path/"adapter_config.json") if path else None]
    return dict(weights=weights, heldout=TEST, legacy=OLD, fresh=file_sha(FRESH),
                code={s:file_sha(Path("zoomrl",s+".py")) for s in files.split()},
                batch=BATCH, budget=LIMIT, generation="BF16 greedy", modes=["greedy","preview"],
                primary="grpo-sft greedy, per-chart paired bootstrap, exact normalized short answers",
                diagnostic="grpo: replay first action, suppress tool opener thereafter")

def capped(processor, model, first):
    """Keep prompt and all first actions identical to the open arm."""
    tok = processor.tokenizer.encode("<tool_call>",add_special_tokens=False)
    assert len(tok) == 1
    class LastTurn:
        config = model.config
        generation_config = model.generation_config
        def generate(self, **kw):
            return model.generate(**kw, suppress_tokens=tok)
    final = generate_open(processor,LastTurn())
    def call(histories,mode,limits):
        if len(histories[0]) == 1:
            assert len(histories) == len(first) and all(n==LIMIT for n in limits)
            return [r["turns"][0] for r in first]
        assert all(len(h)==3 for h in histories)
        return final(histories,mode,limits)
    return call

def evaluate(name, tasks, model_name, arm, p, model, tag):
    import torch
    out = OUT / f"{name}-{model_name}-{arm}"
    out.mkdir(exist_ok=True)
    mode = "preview" if arm=="preview" else "greedy"
    key = dict(lock=tag, split=name, model=model_name, arm=arm)
    open_rows = load(OUT/f"{name}-{model_name}-greedy.json")["rows"] if arm=="once" else None
    gen = generate_open(p,model)
    rows = []
    start = time.monotonic()
    for i in range(0,len(tasks),BATCH):
        batch = tasks[i:i+BATCH]
        f = out / f"{i:04d}.json"
        if not f.exists():
            torch.manual_seed(402000+i)
            policy = capped(p,model,open_rows[i:i+BATCH]) if arm=="once" else gen
            images = [prepare(name,t) for t in batch]
            blind = [dict(sample_id=t["sample_id"], question=t["question"], group="digits",
                          answer="__withheld__") for t in batch]
            try:
                predictions = rollout(blind, images, mode, policy)
            finally:
                for pair in images:
                    for im in pair:
                        im.close()
            for r in predictions:
                assert not r.pop("correct") and (arm!="once" or len(r["calls"])<=1)
                del r["group"]
            replace(f,dict(key=key,rows=predictions))
        d = load(f)
        assert d["key"] == key and [r["id"] for r in d["rows"]] == [t["sample_id"] for t in batch]
        rows.extend(d["rows"])
        if not i or len(rows)%240 == 0:
            print("STEP",name,model_name,arm,len(rows),len(tasks),real.now(),flush=True)
    for r,t in zip(rows,tasks):
        g = r["group"] = t["group"]
        r["correct"] = canonical(r["pred"],g) == canonical(t["answer"],g)
    info = report(rows)
    dest = out.with_suffix(".json")
    result = dict(key=key,info=info,rows=rows)
    if dest.exists():
        assert load(dest)==result
    else:
        replace(dest,result)
    print("DONE",name,model_name,arm,info,round(time.monotonic()-start,1),real.now(),flush=True)

def main():
    import torch, transformers
    assert __debug__
    OUT.mkdir(exist_ok=True)
    new_charts()
    sets = datasets()
    lock = OUT/"protocol.json"
    spec = config()
    if lock.exists():
        assert load(lock)["spec"] == spec
    else:
        replace(lock,dict(spec=spec,start=real.now(),torch=torch.__version__,
                          transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0)))
    tag = file_sha(lock)
    for m,(folder,_) in MODELS.items():
        p,model = build(folder)
        print("READY",m,tag,real.now(),flush=True)
        for arm in ("greedy","preview","once"):
            if arm=="once" and m!="grpo":
                continue
            for name in SETS:
                evaluate(name,sets[name],m,arm,p,model,tag)
        del p,model
        gc.collect()
        torch.cuda.empty_cache()
    print("COMPLETE",real.now(),flush=True)

if __name__=="__main__":
    main()
