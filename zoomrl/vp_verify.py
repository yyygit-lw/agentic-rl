"""Replay the saved completions without generating anything. Processor audit runs on CPU."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from . import real
from .vp_calibrate import (calibration,load_image,play,modes,fingerprints,SAMPLING,SEED,RULE,
                           CAL_SHA,LIMIT,G,RUN)
from .vp_data import read,sha


def visual_tokens(w,h):
    assert w%32==h%32==0
    nw,nh=w//32,h//32
    scale=max(1,math.sqrt(64/(nw*nh)))
    return math.ceil(nw*scale)*math.ceil(nh*scale)


def validate(run,processor=None):
    cfg=json.loads((run/"config.json").read_text())
    perf=json.loads((run/"runtime.json").read_text())
    path=run/"predictions.jsonl"
    assert perf["sha256"]==sha(path.read_bytes())
    assert cfg["tasks"]==CAL_SHA and cfg["scripts"]==fingerprints()
    assert cfg["seed"]==SEED and cfg["sampling"]==SAMPLING and cfg["limit"]==LIMIT
    assert cfg["group_size"]==G and cfg["controls"]=="greedy"
    assert cfg["rules"]==[real.OPTION,real.BOX,RULE] and cfg["tool"]==real.TOOLS["box"]
    assert cfg["revision"]==real.REVISION
    records=iter(read(path))
    checked=Counter()
    for i,t in enumerate(calibration()):
        with load_image(t) as full:
            for mode in modes(t):
                original=[next(records) for _ in range(G if mode=="box" else 1)]
                assert all(row["seed"]==(SEED+i if mode=="box" else None) for row in original)
                active=[iter(r["turns"]) for r in original]
                def replay(histories,current,limits):
                    nonlocal active
                    assert current==mode and len(histories)==len(active)
                    pending=[]
                    result=[]
                    for hist,stream,limit in zip(histories,active,limits):
                        turn=next(stream)
                        images=[x["image"] for m in hist if m["role"] in ("user","tool")
                                for x in m["content"] if x["type"]=="image"]
                        assert len(images)==(1 if len(hist)==1 else 2)
                        assert turn["visual"]==sum(visual_tokens(*im.size) for im in images)
                        ids=turn["token_ids"]
                        assert len(ids)==turn["generated"]<=limit
                        assert turn["eos"]==(ids[-1] in (151645,151643))
                        assert not any(e in (151645,151643) for e in ids[:-1])
                        if not turn["eos"]:
                            assert len(ids)==limit
                        if processor is not None:
                            text=processor.tokenizer.decode(ids[:-1] if turn["eos"] else ids,skip_special_tokens=False)
                            assert text==turn["text"]
                            # Re-encode one input at a time to check the unpadded lengths of the batch.
                            b=processor.apply_chat_template(hist,tools=None if mode=="preview" else real.TOOLS["box"],
                                tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors="pt")
                            assert b["input_ids"].shape[1]==turn["input_tokens"]
                            assert int((b["input_ids"]==processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())==turn["visual"]
                        if len(hist)==1 and mode=="box":
                            obj=real.decode_action(turn["text"])
                            if (turn["eos"] and len(ids)<limit and isinstance(obj,dict) and
                                set(obj)=={"name","arguments"} and obj["name"]=="zoom" and
                                real.rectangle("box",obj["arguments"],*full.size)):
                                pending.append(stream)
                        checked["turns"]+=1
                        result.append(turn)
                    active=pending
                    return result
                verified=play(full,t,mode,replay,cfg["side"])
                for row in original:
                    del row["seed"]
                assert json.loads(json.dumps(verified))==original,(i,mode)
                checked[mode]+=len(original)
    assert next(records,None) is None
    return dict(run=str(run),processor=processor is not None,checked=dict(checked),sha256=perf["sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--processor",action="store_true")
    args=parser.parse_args()
    p=None
    if args.processor:
        import torch
        from transformers import AutoProcessor
        torch.set_num_threads(2)
        p=AutoProcessor.from_pretrained(os.environ["MODEL_PATH"],local_files_only=True)
    for run in args.runs:
        print(json.dumps(validate(run,p)),flush=True)
