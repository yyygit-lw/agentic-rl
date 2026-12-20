"""Build chart_mix_v2. SFT teachers, natural RL prompts and independent bare eval prompts."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json, os
from random import Random
from zipfile import ZipFile
from .mix_index import ROOT, ARCH, SHA, TR, check, SEED, SPLITS, file_sha, read, native, index
from .mix_tasks import build_tasks
from .sft_io import make_record, persist
from .sft_build import real, decode, identity
from .vp_data import save, sha, qkey

INDEX="39b76e8496de1a1c4a76594fde1203977dac81fb28bd936e88a4e5320d77e12d"

def init():
    global archive
    archive=ZipFile(ARCH)

def generate(item,raw,questions,z):
    name=item["source"]
    if item["family"]=="other":return []
    d=json.loads(z.read(TR+"annotations/"+name+".json"))
    csv=z.read(TR+"tables/"+name+".csv")
    return build_tasks(name,raw,d,csv,questions)

def source(item):
    name,qa=item
    src=name["source"]
    record=archive.read(TR+"png/"+src+".png")
    assert sha(record)==name["sha256"]
    im=decode(record)
    if not name["prior"]:assert all(name[k]==v for k,v in identity(record,im).items())
    try:
        tasks=generate(name,im,qa,archive)
        skipped=None
    except (KeyError,IndexError,ValueError,TypeError,UnicodeError) as err:
        skipped=type(err).__name__+"/"+str(err)[:60]
        tasks=[]
    if not (tasks or qa):return None,[],[],skipped
    p=ROOT/"sources"/(src+".png")
    if p.exists():assert file_sha(p)==name["sha256"]
    else:p.write_bytes(record)
    preview=persist(ROOT,real.resize(im,384))
    rows=[]
    if name["split"]=="train":
        rows=[make_record(ROOT,t,im) for t in tasks]
    return dict(**name,preview=preview),tasks,rows,skipped

def prompt(item,uid,question):
    return dict(sample_id=uid,source=item["source"],sha=item["sha256"],preview=item["preview"],question=question)

def describe(tasks):
    return dict(rows=len(tasks),images=len({t["source"] for t in tasks}),
                groups=dict(Counter(t["group"] for t in tasks)),
                origins=dict(Counter(t.get("origin",t.get("support",{}).get("origin","program")) for t in tasks)))

def stats(demos):
    return dict(**describe(demos),ops=dict(Counter(t["op"] for t in demos)),
                zooms=dict(Counter(str(len(t["boxes"])) for t in demos)),
                pairs=len({t["pair"] for t in demos if t["pair"]}))

def main():
    assert __debug__
    if not (ROOT/"index.jsonl").exists():index()
    else:check(ARCH)
    assert file_sha(ROOT/"index.jsonl")==INDEX
    (ROOT/"sources").mkdir(exist_ok=True)
    (ROOT/"private").mkdir(exist_ok=True)
    with ZipFile(ARCH) as z:
        qa=native(z)
    items=read(ROOT/"index.jsonl")
    sources=[];train=[];skip=Counter()
    groups=defaultdict(list)
    unlabelled=defaultdict(list)
    native_gold=defaultdict(list)
    with ProcessPoolExecutor(max_workers=5,initializer=init) as pool:
        jobs=((t,qa.get(t["source"],[])) for t in items)
        for i,(item,tasks,records,err) in enumerate(pool.map(source,jobs,chunksize=12)):
            if err:skip[err]+=1
            if item:
                sources.append(item)
                s=item["split"]
                train.extend(records)
                groups[s].extend(tasks)
                if s!="train":
                    unlabelled[s].extend(prompt(item,t["id"],t["question"]) for t in tasks)
            if i%1500==0:print("BUILD",i,len(train),len(sources),skip.most_common(3),flush=True)
    # Keep at most one original prompt per image, prioritize human questions. Exclude prompts already taught.
    known=defaultdict(set)
    for tasks in groups.values():
        for t in tasks:known[t["source"]].add(qkey(t["question"]))
    for item in sources:
        src=item["source"]
        item["native"]=False
        options=[q for q in qa.get(src,[]) if qkey(q["question"]) not in known[src]]
        if not options:continue
        Random(f"{SEED}-{src}").shuffle(options)
        q=min(options,key=lambda a:a["origin"]!="human")
        item["native"]=True
        s=item["split"]
        uid=f'cq_{q["origin"]}_{q["row"]:05d}'
        native_gold[s].append(dict(id=uid,source=src,**q))
        unlabelled["native_"+s].append(prompt(item,uid,q["question"]))
    for tag,rows in [("train",train),*unlabelled.items()]:
        Random(f"{SEED}-{tag}").shuffle(rows)
    assert len(train)==len(groups["train"]) and len(train)==len({r["id"] for r in train})
    files={"sources":sources,"train":train}
    for s in SPLITS:
        files["private/"+s]=groups[s]
        files["private/native_"+s]=native_gold[s]
        files["rl" if s=="train" else "native_"+s]=unlabelled["native_"+s]
        if s!="train":files[s]=unlabelled[s]
    digests={k:save(ROOT/(k+".jsonl"),v) for k,v in files.items()}
    info=dict(seed=SEED,archive=SHA,index=INDEX,files=digests,exceptions=dict(skip),
        scripts={k:file_sha(Path("zoomrl",k+".py")) for k in
                 ("mix_index","mix_tasks","mix_build","sft_points","sft_build","sft_io","chart_data","real","chart_open")},
        mixed={s:stats(groups[s]) for s in SPLITS},
        native={s:describe(native_gold[s]) for s in SPLITS},
        charts={s:len({t["source"] for t in sources if t["split"]==s}) for s in SPLITS})
    save(ROOT/"manifest.jsonl",[info])
    print("BUILT",json.dumps(info["mixed"]),info["native"],dict(skip),file_sha(ROOT/"manifest.jsonl"))

if __name__=="__main__":
    os.umask(0o077)
    main()
