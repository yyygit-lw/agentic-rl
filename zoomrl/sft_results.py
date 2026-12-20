"""Paired validation of the final LoRA against the original frozen model. Offline, CPU."""
from collections import Counter
from pathlib import Path
import argparse,math,re,statistics,tarfile
from .sft_baseline import OUT as BASE, ROOT,real,load,file_sha,read,tasks,prepare,report
from .sft_finetune import OUT,STEPS,BATCH,N
from .sft_validate import MODES,audit_train,evaluation_key
from .sft_base_report import cluster_pair,hits,numeric_rescue
from .chart_report import verify,detail
from .rl_metrics import csvout

DEST=Path("reports/sft_v1")
KINDS=("base_preview","base_greedy","sft_preview","sft_greedy")

def unpack(path,digest):
    if not digest or file_sha(path)!=digest:raise ValueError("archive checksum")
    names=set()
    allowed=r"sft-v1-train\.log|sft-v1/(?:protocol\.json|last\.json|optim[01]\.pt|metrics/\d{4}\.json|s0966/(?:adapter_config\.json|adapter_model\.safetensors|step\.json|README\.md)|eval/(?:preview|greedy)\.json)"
    with tarfile.open(path) as archive:
        for entry in archive:
            if entry.isdir() and entry.name in ("sft-v1/metrics","sft-v1/s0966"):continue
            name=entry.name
            if not (re.fullmatch(allowed,name) and entry.isfile() and not entry.linkname and
                    name not in names and 0<entry.size<160_000_000):raise ValueError(name)
            names.add(name)
            dest=Path("runs")/name
            if dest.exists():
                if dest.read_bytes()!=archive.extractfile(entry).read():raise FileExistsError(name)
            else:archive.extract(entry,"runs",filter="data")

def training(logs):
    blocks=[]
    for i in range(0,STEPS,50):
        block=logs[i:i+50]
        def average(key,wt):
            return sum(r[key]*wt(r) for r in block)/max(1,sum(wt(r) for r in block))
        blocks.append(dict(first=i+1,last=i+len(block),seen=min(N,(i+len(block))*BATCH),
            loss=average("loss",lambda r:len(r["ids"])),
            tool_nll=average("action_nll",lambda r:r["action_tokens"]),
            answer_nll=average("answer_nll",lambda r:r["answer_tokens"]),
            last_lr=block[-1]["lr"],last_at=block[-1]["at"],peak_mib=max(r["peak_mib"] for r in block)))
    csvout(DEST/"training.csv",blocks)
    print("TRAIN",len(logs),sum(len(d["ids"]) for d in logs),
          "target tokens",sum(d["action_tokens"] for d in logs),sum(d["answer_tokens"] for d in logs))
    print("FIRST",blocks[0],"LAST",blocks[-1])
    print("LAST50",statistics.mean(r["loss"] for r in logs[-50:]))

def audit():
    assert __debug__
    last,logs=audit_train()
    data=tasks()
    m=load(ROOT/"manifest.json")
    assert file_sha(ROOT/"evidence.jsonl")==m["sha256"]["evidence"]
    ev={t["id"]:t for t in read(ROOT/"evidence.jsonl") if t["split"]=="dev"}
    assert len(ev)==len(data)
    assert not ({k.rsplit("_",1)[0] for r in logs for k in r["ids"]}&{t["source"] for t in data})
    preds={}
    for mode in MODES:
        for kind,folder in (("base",BASE),("sft",OUT/"eval")):
            d=load(folder/(mode+".json"))
            if kind=="sft":assert d["key"]==evaluation_key(last,mode)
            else:assert d["arm"]==mode and d["protocol"]==file_sha(BASE/"protocol.json")
            assert d["info"]==report(d["rows"])
            assert [r["id"] for r in d["rows"]]==[t["sample_id"] for t in data]
            preds[kind+"_"+mode]=d["rows"]
    rows=[]
    for j,t in enumerate(data):
        pair=prepare(t)
        q=ev[t["sample_id"]]
        assert q["answer"]==t["answer"] and q["question"]==t["question"] and t["refs"]==q["boxes"]
        e=dict(q=q)
        for k,rr in preds.items():
            r=rr[j]
            assert not any(u.get("scripted") for u in r["turns"])
            verify(t,r,pair,True,k.split("_")[1])
            e[k]=r
        for im in pair:im.close()
        rows.append(e)
    return rows,logs

def coverage(e,k):
    return hits(dict(q=e["q"],greedy=e[k]))

def info(rows,k):
    preds=[e[k] for e in rows]
    out=detail(preds)
    seqs=[coverage(e,k) for e in rows]
    return dict(model=k,**out,
        direct=sum(not s for s in seqs),once=sum(len(s)==1 for s in seqs),
        two_targets=sum(bool(s) and s[-1]==2 for s in seqs),
        extra_target=sum(len(s)>1 and s[-1]>s[0] for s in seqs),
        completed_pair=sum(len(s)>1 and s[0]<2 and s[-1]==2 for s in seqs),
        rescues=sum(numeric_rescue(r,e["q"]["answer"]) for e,r in zip(rows,preds)),
        matching_ref_count=sum(len(s)==len(e["q"]["boxes"]) for e,s in zip(rows,seqs)))

def tables(rows):
    scores=[];deltas=[];bycalls=[];paired=[]
    subsets={"all":rows}
    text={r["messages"][0]["content"][1]["text"].rsplit("\n",1)[-1]
          for r in read(ROOT/"train.jsonl")}
    subsets["seen_text"]=[e for e in rows if e["q"]["question"] in text]
    subsets["new_text"]=[e for e in rows if e["q"]["question"] not in text]
    for i in range(3):
        subsets["ref"+str(i)]=[e for e in rows if len(e["q"]["boxes"])==i]
    for op in ("count","read","sum","difference"):
        subsets[op]=[e for e in rows if e["q"]["op"]==op]
    for tag,group in subsets.items():
        for k in KINDS:
            scores.append(dict(subset=tag,**info(group,k)))
        if tag not in ("all","ref2"):continue
        for new,old in (("sft_greedy","base_greedy"),("sft_greedy","sft_preview"),
                        ("sft_preview","base_preview"),("sft_greedy","base_preview")):
            deltas.append(dict(subset=tag,**cluster_pair(group,new,old)))
        for k in ("base_greedy","sft_greedy"):
            counter=Counter((len(e[k]["calls"]), (coverage(e,k) or [0])[-1], e[k]["correct"]) for e in group)
            for i,j in sorted({(i,j) for i,j,_ in counter}):
                bycalls.append(dict(subset=tag,model=k,calls=i,targets=j,
                        n=counter[i,j,True]+counter[i,j,False],correct=counter[i,j,True]))
    for e in rows:
        q=e["q"]
        row=dict(id=q["id"],source=q["source"],op=q["op"],answer=q["answer"],refs=len(q["boxes"]))
        for k in KINDS:
            r=e[k]
            row.update({k+"_pred":r["pred"],k+"_correct":int(r["correct"]),k+"_reason":r["reason"]})
            if k.endswith("greedy"):
                seq=coverage(e,k)
                row.update({k+"_calls":len(seq),k+"_first":(seq or [0])[0],k+"_covered":(seq or [0])[-1]})
        paired.append(row)
    for name,table in [("scores",scores),("effects",deltas),("coverage",bycalls),("paired",paired)]:
        csvout(DEST/(name+".csv"),table)
    for r in scores:
        if r["subset"] in ("all","ref2"):
            print(r["subset"],r["model"],*(r[k] for k in (
                "ok","n","calls","total","multi","correct_multi","invalid","two_targets","completed_pair")),
                "visual",round(r["visual"],1))
    for d in deltas:print(d)
    return scores,deltas

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--digest")
    args=ap.parse_args()
    if args.archive:unpack(args.archive,args.digest)
    DEST.mkdir(exist_ok=True,parents=True)
    rows,logs=audit()
    training(logs)
    tables(rows)
    print("AUDIT OK",file_sha(OUT/"last.json"))

if __name__=="__main__":main()
