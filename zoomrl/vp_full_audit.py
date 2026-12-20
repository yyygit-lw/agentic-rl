"""Verify completed CPU chunks, including multi-image routing, without modifying any model."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
from pathlib import Path
import time
from . import real
from .vp_full import (OUT,SIDE,SPLITS,G,LIMIT,MODES,SAMPLING,RULE,SEED,act,canonical,data,dump,
                      scripts,read,sha,prepare,start,validate_order,visual_tokens)


def config(run):
    c=json.loads((run/"config.json").read_text())
    assert c["scripts"]==scripts() and c["revision"]==real.REVISION
    assert c["tasks"]=={k:list(v) for k,v in SPLITS.items()}
    assert c["group_size"]==G and c["sampling"]==SAMPLING and c["seed"]==SEED
    assert c["rules"]==[real.OPTION,real.BOX,RULE] and c["tool"]==real.TOOLS["box"]
    assert c["side"]==SIDE and c["limit"]==LIMIT and tuple(c["modes"])==MODES
    assert c["max_tool_calls"]==1
    return c


def check(t,records,processor=None,reencode=False):
    counts=Counter(questions=1)
    if processor is not None:
        full,view=prepare(t)
        size=list(view.size)
    else:
        full=view=None
        size=[max(32,round(x*SIDE/max(t["width"],t["height"])/32)*32) for x in (t["width"],t["height"])]
    for r in records:
        mode=r["mode"]
        assert r["id"]==t["sample_id"] and r["group"]==t["group"]
        assert r["preview_size"]==size
        counts[mode]+=1
        turns=r["turns"]
        assert 1<=len(turns)<=2
        left=LIMIT
        args=real.reference(t,mode) if mode=="box_ref" else None
        forced=args is not None
        if reencode:
            history=start(view,t["question"],mode)
        for j,turn in enumerate(turns):
            tokens=turn["token_ids"]
            assert 0<len(tokens)==turn["generated"]<=left
            left-=len(tokens)
            assert turn["eos"]==(tokens[-1] in (151643,151645))
            assert not any(v in (151643,151645) for v in tokens[:-1])
            assert turn["eos"] or left==0
            if processor is not None:
                assert turn["text"]==processor.tokenizer.decode(tokens[:-1] if turn["eos"] else tokens,
                                                              skip_special_tokens=False)
            counts["turns"]+=1
            visual=visual_tokens(*size)
            if args is not None:
                visual+=visual_tokens(*r["call"]["size"])
                if reencode:
                    real.add_crop(history,full,"box",args)
            assert turn["visual"]==visual
            if reencode:
                sub=processor.apply_chat_template(history,tools=None if mode=="preview" else real.TOOLS["box"],
                                        tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
                assert sub["input_ids"].shape[1]==turn["input_tokens"]
                counts["checked_input_lengths"]+=1
            reason,pred=act(turn,mode in ("box","greedy") and j==0)
            if reason=="zoom":
                if real.rectangle("box",pred,t["width"],t["height"]) is None:
                    reason,pred="invalid_coordinates",None
                else:
                    args=pred
                    reason,pred="truncated",None
                    if left>0:
                        assert len(turns)==2 and j==0
                        continue
            assert j==len(turns)-1
        assert (r["pred"],r["reason"])==(pred,reason)
        assert r["correct"]==(canonical(pred,t["group"])==canonical(t["answer"],t["group"]))
        call=r["call"]
        assert bool(call)==bool(args)
        if call:
            rect=real.rectangle("box",args,t["width"],t["height"])
            assert call["args"]==args and rect==call["rect"]
            assert call["coverage"]==(real.coverage(rect,t["bbox"]) if t["bbox"] else None)
            if forced:
                assert call["coverage"]==1
            if full is not None:
                tile=real.rgb(full,rect)
                assert sha(tile.tobytes())==call["crop_sha256"] and list(tile.size)==call["size"]
            counts["crops"]+=1
    if full is not None:
        full.close()
        view.close()
    return counts


def chunk(name,index,batch,rows):
    validate_order(rows,batch)
    seed=SEED+100000*(list(SPLITS).index(name)+1)+index
    bundle=defaultdict(list)
    for r in rows:
        assert r["batch"]==index and r["split"]==name
        assert r["batch_seed"]==(seed if r["mode"]=="box" else None)
        bundle[r["id"]].append(r)
    return [bundle[t["sample_id"]] for t in batch]


def wait_for(p,watch):
    if not watch and not p.exists():
        raise FileNotFoundError(p)
    since=time.monotonic()
    while not p.exists():
        if time.monotonic()-since>600:
            raise TimeoutError(p)
        time.sleep(4)


def verify(run,watch):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    processor=AutoProcessor.from_pretrained(os.environ["MODEL_PATH"],local_files_only=True)
    bs=config(run)["batch_questions"]
    info=dict(scripts=scripts(),audit_script=sha(Path(__file__).read_bytes()),splits={})
    with ThreadPoolExecutor(max_workers=3) as executor:
        for name,tasks in data().items():
            dest=run/name
            counters=Counter()
            chunks=[]
            for i,k in enumerate(range(0,len(tasks),bs)):
                path=dest/"chunks"/f"{i:04}.jsonl"
                wait_for(path,watch)
                block=tasks[k:k+bs]
                ordered=chunk(name,i,block,read(path))
                chunks.append(path.read_bytes())
                # One question in each batch is also tokenized again without padding.
                counters.update(check(block[0],ordered[0],processor,True))
                futures=[executor.submit(check,t,rows,processor,False) for t,rows in zip(block[1:],ordered[1:])]
                for f in futures:
                    counters.update(f.result())
                if i%10==0:
                    print(name,"replayed",counters["questions"],flush=True)
            wait_for(dest/"manifest.json",watch)
            raw=(dest/"predictions.jsonl").read_bytes()
            assert raw==b"".join(chunks)
            manifest=json.loads((dest/"manifest.json").read_text())
            assert manifest["sha256"]==sha(raw) and manifest["tasks"]==SPLITS[name][1]
            info["splits"][name]=dict(counters,sha256=sha(raw))
            print(name,"verified",dict(counters),flush=True)
    wait_for(run/"runtime.json",watch)
    dump(run/"audit.json",info)
    print("audit finished",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,default=OUT)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    verify(args.run,args.watch)
