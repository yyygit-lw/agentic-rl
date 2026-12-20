"""Train-only calibration. Batch four free trajectories, keep greedy controls separate."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import time
from PIL import Image

from . import real
from .rollout import SAMPLING,G
from .vp_data import ROOT,SEED,canonical,read,sha,QUOTA,CATEGORIES

RUN=Path("runs/vp1-cal100")
CAL_SHA="bdd31acfd16d18d8f4889d148b2fd93cafca4beb8e51311e6a1cd66b87cf0bb4"
RULE=("Give only one word or one number. For counts and numbers, use digits and keep leading zeros. "
      "For colors, use one English color word. Do not explain.")
LIMIT=128


def fingerprints():
    return {s:sha(Path("zoomrl",s+".py").read_bytes()) for s in
            ("vp_calibrate","vp_data","real","rollout","pilot","scenes")}


def calibration():
    path=ROOT/"calibration.jsonl"
    assert sha(path.read_bytes())==CAL_SHA
    rows=read(path)
    assert len({t["sha256"] for t in rows})==len(rows)==100
    assert all(t["pool"]=="calibration" for t in rows)
    assert Counter(t["group"] for t in rows)==dict(zip(CATEGORIES,QUOTA["calibration"]))
    return rows


def load_image(t):
    path=ROOT/"images"/(t["sample_id"]+".jpg")
    assert sha(path.read_bytes())==t["sha256"]
    with Image.open(path) as image:
        assert image.size==(t["width"],t["height"]) and image.getexif().get(274,1)==1
        return image.convert("RGB")


def start(preview,question,mode):
    instruction=("" if mode=="preview" else real.OPTION+real.BOX)+RULE
    return [{"role":"user","content":[dict(type="image",image=preview),
                                       dict(type="text",text=instruction+"\n"+question)]}]


def act(turn,can_zoom):
    if not turn["eos"]:
        return "truncated",None
    obj=real.decode_action(turn["text"])
    if isinstance(obj,str):
        word=real.norm(obj)
        return ("answer",word) if re.fullmatch("[a-z]+|[0-9]+",word) else ("bad_format",None)
    if (not can_zoom or not isinstance(obj,dict) or set(obj)!={"name","arguments"} or obj["name"]!="zoom"):
        return "invalid_or_repeated",None
    return "zoom",obj["arguments"]


def play(full,t,mode,generate,side=384):
    assert mode in ("box","preview","box_ref")
    count=G if mode=="box" else 1
    view=real.resize(full,side)
    contexts=[start(view,t["question"],mode) for _ in range(count)]
    calls=[None]*count
    if mode=="box_ref":
        assert t["bbox"]
        calls[0]=real.add_crop(contexts[0],full,"box",real.reference(t,mode))
        assert calls[0]
    turns=[[] for _ in contexts]
    budgets=[LIMIT]*count
    results=[None]*count
    pending=list(range(count))
    for step in range(2):
        if not pending:
            break
        replies=generate([contexts[j] for j in pending],mode,[budgets[j] for j in pending])
        assert len(replies)==len(pending)
        again=[]
        for j,turn in zip(pending,replies):
            turns[j].append(turn)
            assert 0<turn["generated"]<=budgets[j]
            budgets[j]-=turn["generated"]
            reason,pred=act(turn,mode=="box" and step==0)
            if reason=="zoom":
                calls[j]=real.add_crop(contexts[j],full,"box",pred)
                if calls[j] and budgets[j]:
                    again.append(j)
                    continue
                pred=None
                reason="truncated" if calls[j] else "invalid_coordinates"
            call=calls[j]
            if call:
                call["coverage"]=real.coverage(call["rect"],t["bbox"]) if t["bbox"] else None
            correct=canonical(pred,t["group"])==canonical(t["answer"],t["group"])
            results[j]=dict(id=t["sample_id"],mode=mode,draw=j if mode=="box" else None,
                            group=t["group"],pred=pred,correct=correct,reason=reason,
                            call=call,turns=turns[j],preview_size=view.size)
        pending=again
    assert not pending and all(results)
    return results


def modes(t):
    return ["preview","box"]+(["box_ref"] if t["bbox"] else [])


def evaluate(out,side):
    import torch
    import transformers
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,GenerationConfig
    begin=time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rows=calibration()
    path=Path(os.environ["MODEL_PATH"])
    meta=json.loads((path.parent/f"{path.name}.{real.REVISION}.json").read_text())
    assert meta["revision"]==real.REVISION and meta["repo"]=="Qwen/Qwen3-VL-4B-Instruct"
    out.mkdir(parents=True,exist_ok=False)
    conf=dict(start=real.now(),tasks=CAL_SHA,scripts=fingerprints(),group_size=G,sampling=SAMPLING,
              controls="greedy",seed=SEED,repo=meta["repo"],revision=real.REVISION,torch=torch.__version__,
              transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),side=side,limit=LIMIT,
              dtype="bfloat16",attn="sdpa",rules=[real.OPTION,real.BOX,RULE],tool=real.TOOLS["box"])
    (out/"config.json").write_text(json.dumps(conf,indent=2)+"\n")
    processor=AutoProcessor.from_pretrained(path,local_files_only=True)
    processor.tokenizer.padding_side="left"
    model=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
            device_map={"":0},attn_implementation="sdpa",use_kernels=False).eval()
    stop=model.generation_config.eos_token_id
    stop=stop if isinstance(stop,list) else [stop]
    pad=model.generation_config.pad_token_id

    @torch.inference_mode()
    def generate(histories,mode,limits):
        tools=None if mode=="preview" else real.TOOLS["box"]
        batch=processor.apply_chat_template(histories,tools=tools,tokenize=True,add_generation_prompt=True,
                                          padding=True,return_tensors="pt",return_dict=True)
        ids=batch["input_ids"]
        assert ids.shape[0]==len(histories)
        assert int(batch["attention_mask"][:,-1].sum())==len(histories)
        assert batch["image_grid_thw"].shape[0]==sum(1+int(len(h)>1) for h in histories)
        lengths=batch["attention_mask"].sum(1).tolist()
        visuals=(ids==model.config.image_token_id).sum(1).tolist()
        params=SAMPLING if mode=="box" else dict(do_sample=False,temperature=1.,top_p=1.,top_k=50)
        cfg=GenerationConfig(**params,num_beams=1,max_new_tokens=max(limits),use_cache=True,
                             pad_token_id=pad,eos_token_id=stop)
        seq=model.generate(**batch.to("cuda:0"),generation_config=cfg)[:,ids.shape[1]:].tolist()
        turns=[]
        for j,generated in enumerate(seq):
            tokens=generated[:limits[j]]
            end=next((k for k,x in enumerate(tokens) if x in stop),None)
            if end is not None:
                tokens=tokens[:end+1]
            text=processor.tokenizer.decode(tokens if end is None else tokens[:-1],skip_special_tokens=False)
            turns.append(dict(text=text,input_tokens=lengths[j],visual=visuals[j],generated=len(tokens),
                              eos=end is not None,token_ids=tokens))
        return turns

    counts=Counter()
    tic=time.perf_counter()
    with (out/"predictions.jsonl").open("x",buffering=1) as f:
        for i,t in enumerate(rows):
            with load_image(t) as full:
                for mode in modes(t):
                    torch.manual_seed(SEED+i)
                    for r in play(full,t,mode,generate,side):
                        r["seed"]=SEED+i if mode=="box" else None
                        print(json.dumps(r,separators=(",",":")),file=f)
                        counts[mode]+=int(r["correct"])
                        if mode=="box":
                            counts["calls"]+=bool(r["call"])
                            counts["direct"]+=r["reason"]=="answer" and not r["call"]
            if i%5==4 or i==0:
                print(i+1,dict(counts),"elapsed",round(time.perf_counter()-tic,2),flush=True)
    runtime=dict(end=real.now(),eval_s=round(time.perf_counter()-tic,2),total_s=round(time.perf_counter()-begin,2),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                 sha256=sha((out/"predictions.jsonl").read_bytes()))
    (out/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    print(runtime)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--side",type=int,default=384,choices=[384,768,1152])
    args=parser.parse_args()
    os.environ["HF_HUB_OFFLINE"]="1"
    evaluate(args.output,args.side)
