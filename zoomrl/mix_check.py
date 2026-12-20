"""Rebuild visual inputs from the pinned source and verify splits, answers and masks."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse, json, os, re
from zipfile import ZipFile
from . import mix_build as builder
from .mix_index import ROOT, ARCH, TR, SEED, SHA, SPLITS, blacklist, native, check
from .sft_build import identity, decode, Guard
from .sft_io import read, file_sha, make_record, view_path, load_messages, encode_record
from .vp_data import save, qkey
from . import real

def locked():
    assert __debug__
    m,=read(ROOT/"manifest.jsonl")
    assert m["index"]==builder.INDEX==file_sha(ROOT/"index.jsonl")
    assert m["seed"]==SEED and m["archive"]==SHA
    for name,digest in m["files"].items():
        assert file_sha(ROOT/(name+".jsonl"))==digest
    for name,digest in m["scripts"].items():
        assert file_sha(Path("zoomrl",name+".py"))==digest
    return m

def confirm(t):
    op=t["op"];a=t["answer"];e=t["support"]
    assert re.fullmatch("[0-9]+|[A-Za-z]+",a)
    assert 0<=len(t["boxes"])==len(t["targets"])<=2
    assert len(t["boxes"]) or op in ("compare","count","series_count")
    if op in ("sum","difference"):
        x,y=[p["value"] for p in e["operands"]]
        assert int(a)==(x+y if op=="sum" else abs(x-y))
    if op=="compare":
        x,y=map(float,e["values"])
        assert x!=y and a==e["labels"][int((y>x)==(e["direction"]=="higher"))]
    if op=="series":
        vs=list(map(float,e["values"]))
        v=(max if e["rank"]=="highest" else min)(vs)
        assert vs.count(v)==1 and a==e["labels"][vs.index(v)]
    if op in ("legend","rank_label","lookup"):assert a==e["label"]
    if op=="color":assert a==e["color"]
    if op=="rank_value":assert int(a)==float(e["number"])

def paired(tasks):
    tags=defaultdict(list)
    for t in tasks:
        confirm(t)
        if t["pair"]:tags[t["pair"]].append(t)
    for pair in tags.values():
        assert len(pair)==2
        x,y=pair
        assert x["source"]==y["source"] and x["support"]==y["support"]
        if x["op"]=="rank_label":
            assert y["op"]=="rank_value" and x["boxes"]!=y["boxes"]
        else:
            assert x["op"]=="color" and y["op"]=="legend" and x["boxes"]==y["boxes"]
    return len(tags)

def guard(items):
    blocked,train=blacklist()
    seen=Guard()
    for t in blocked:seen.add(t)
    for t in train.values():seen.add(t)
    for t in items:
        n=t["source"]
        assert t["prior"]==(n in train)
        if n in train:
            assert t["split"]=="train" and t["sha256"]==train[n]["sha256"]
        else:
            assert not seen.seen(t)
            seen.add(t)

def replay(job):
    item,questions,expected,train,restore=job
    src=item["source"]
    path=ROOT/"sources"/(src+".png")
    if restore and not path.exists():path.write_bytes(builder.archive.read(TR+"png/"+src+".png"))
    raw=path.read_bytes(); im=decode(raw)
    assert all(item[k]==v for k,v in identity(raw,im).items())
    preview=real.resize(im,384)
    assert item["preview"]==view_path(preview)
    if restore:builder.persist(ROOT,preview)
    from PIL import Image
    with Image.open(ROOT/item["preview"]) as saved:assert view_path(saved)==item["preview"]
    if expected:
        assert builder.generate(item,im,questions,builder.archive)==expected
    for t in expected:
        if item["split"]=="train":
            row=train[t["id"]]
            assert row==make_record(ROOT,t,im,write=restore)
            msgs=load_messages(row,ROOT)
            assert len(msgs)==2+2*len(t["boxes"])
            assert msgs[-1]=={"role":"assistant","content":t["answer"]}
            for msg in msgs:
                if isinstance(msg["content"],list):msg["content"][0]["image"].close()
    return len(train)

def audit(restore):
    m=locked()
    check(ARCH)
    (ROOT/"sources").mkdir(exist_ok=True)
    sources=read(ROOT/"sources.jsonl")
    lookup={t["source"]:t for t in sources}
    assert len(sources)==len(lookup)
    assigned={t["source"]:t for t in read(ROOT/"index.jsonl")}
    assert all(all(v==assigned[t["source"]][k] for k,v in t.items() if k not in ("native","preview")) for t in sources)
    guard(sources)
    with ZipFile(ARCH) as z:qa=native(z)
    seen=set(); teachers=defaultdict(list); records=defaultdict(dict)
    for r in read(ROOT/"train.jsonl"):
        records[r["id"].rsplit("_",1)[0][4:]][r["id"]]=r
    for split in SPLITS:
        demos=read(ROOT/"private"/(split+".jsonl"))
        original=read(ROOT/"private"/("native_"+split+".jsonl"))
        expected=json.loads(json.dumps(builder.stats(demos)))
        assert expected==m["mixed"][split] and builder.describe(original)==m["native"][split]
        assert paired(demos)==expected["pairs"]
        assert len({q["source"] for q in original})==len(original)
        assert len({(t["source"],t["question"]) for t in demos})==len(demos)
        for q in demos:
            teachers[q["source"]].append(q)
            if q["op"].startswith("native_"):
                assert any(all(r[k]==q[k] for k in ("question","answer","group")) and
                           all(r[k]==q["support"][k] for k in ("origin","row")) for r in qa[q["source"]])
        for q in original:
            name=q["source"]
            assert any(all(q[k]==v for k,v in r.items()) for r in qa[name])
            assert qkey(q["question"]) not in {qkey(t["question"]) for t in teachers[name]}
        for part,labels in [(split,demos),("rl" if split=="train" else "native_"+split,original)]:
            for t in labels:
                assert lookup[t["source"]]["split"]==split and t["id"] not in seen
                seen.add(t["id"])
            if part=="train":continue
            actual=read(ROOT/(part+".jsonl"))
            assert len(actual)==len(labels)
            gold={t["id"]:t for t in labels}
            assert set(gold)=={t["sample_id"] for t in actual}
            for r in actual:
                t=gold[r["sample_id"]]
                assert r==builder.prompt(lookup[t["source"]],t["id"],t["question"])
        print("SPLIT",split,len(demos),len(original),expected["pairs"],flush=True)
    jobs=((t,qa.get(t["source"],[]),teachers[t["source"]],records[t["source"]],restore) for t in sources)
    with ProcessPoolExecutor(max_workers=5,initializer=builder.init) as pool:
        n=0
        for i,actual in enumerate(pool.map(replay,jobs,chunksize=16),1):
            n+=actual
            if i%3000==0:print("REPLAY",i,n,flush=True)
    assert n==len(read(ROOT/"train.jsonl"))==m["mixed"]["train"]["rows"]
    print("VERIFIED",len(sources),n,file_sha(ROOT/"manifest.jsonl"),flush=True)

def init_encode():
    global processor
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    processor=AutoProcessor.from_pretrained(os.environ["MODEL_PATH"],local_files_only=True)

def encode(row):
    b=encode_record(processor,row,ROOT)
    mask=b["labels"]!=-100
    assert mask.any() and (b["labels"][mask]==b["input_ids"][mask]).all()
    n=len(b["image_grid_thw"])-1
    assert n==sum("tool_calls" in m for m in row["messages"])
    return n,int(mask.sum()),int(b["input_ids"].shape[-1])

def validate():
    m=locked()
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    rows=read(ROOT/"train.jsonl")
    by=defaultdict(list)
    with ProcessPoolExecutor(max_workers=4,initializer=init_encode) as pool:
        for i,(n,masked,size) in enumerate(pool.map(encode,rows,chunksize=24),1):
            by[str(n)].append((masked,size))
            if i%4000==0:print("ENCODE",i,flush=True)
    assert {k:len(v) for k,v in by.items()}==m["mixed"]["train"]["zooms"]
    out={k:dict(n=len(v),target_min=min(a for a,b in v),target_max=max(a for a,b in v),
                sequence_max=max(b for a,b in v),above_896=sum(b>896 for a,b in v)) for k,v in by.items()}
    digest=save(ROOT/"encoding.jsonl",[dict(training=m["files"]["train"],groups=out)])
    print("ENCODED",out,digest,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--restore",action="store_true")
    ap.add_argument("--encode",action="store_true")
    ap.add_argument("--encode-only",action="store_true")
    args=ap.parse_args()
    if not args.encode_only:audit(args.restore)
    if args.encode or args.encode_only:validate()
