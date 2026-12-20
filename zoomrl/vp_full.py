"""Locked baseline over all VP1 splits. No optimizer or data selection."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

from . import real
from .vp_calibrate import (load_image,act,start,fingerprints,canonical,read,sha,ROOT,SEED,
                           SAMPLING,RULE,G,LIMIT)
from .vp_verify import visual_tokens

OUT=Path("runs/vp1-full-v1")
SIDE=384
SPLITS={
    "train":(1600,"52a4e5007e9008d6ee8752c39f748b63c24a6fa1f255bc0411f9202aecc02c12"),
    "validation":(150,"7b62e30b1a3f9055abff6b1f4fc9f050fc1a8407e0f2247abd429e2ff2545640"),
    "test":(300,"afe7c6347f6501a67a6feb26cdc21fb66772e3ff72a80929d8b4b00431722e89")}
MODES=("preview","greedy","box","box_ref")


def data():
    seen=set()
    splits={}
    for name,(n,h) in SPLITS.items():
        path=ROOT/(name+".jsonl")
        if sha(path.read_bytes())!=h:
            raise ValueError("Frozen split mismatch "+name)
        tasks=read(path)
        assert len(tasks)==n
        for task in tasks:
            assert task["sha256"] not in seen
            seen.add(task["sha256"])
        splits[name]=tasks
    return splits


def scripts():
    return {**fingerprints(),**{s:sha(Path("zoomrl",s+".py").read_bytes()) for s in ("vp_full","vp_verify")}}


def prepare(t):
    full=load_image(t)
    return full,real.resize(full,SIDE)


def play_batch(tasks,images,mode,generate):
    """Keep each image, history and generation budget bound to its source row."""
    assert mode in MODES
    sample=mode=="box"
    jobs=[]
    for i,t in enumerate(tasks):
        if mode=="box_ref" and not t["bbox"]:
            continue
        full,view=images[i]
        for j in range(G if sample else 1):
            history=start(view,t["question"],mode)
            call=None
            if mode=="box_ref":
                call=real.add_crop(history,full,"box",real.reference(t,mode))
                assert call
            jobs.append(dict(i=i,history=history,draw=j if sample else None,call=call,left=LIMIT,turns=[]))
    active=jobs
    for step in range(2):
        if not active:
            break
        replies=generate([r["history"] for r in active],mode,[r["left"] for r in active])
        assert len(replies)==len(active)
        pending=[]
        for item,turn in zip(active,replies):
            i=item["i"]
            full,view=images[i]
            expected=visual_tokens(*view.size)
            if item["call"]:
                expected+=visual_tokens(*item["call"]["size"])
            assert turn["visual"]==expected and 0<turn["generated"]<=item["left"]
            item["turns"].append(turn)
            item["left"]-=turn["generated"]
            reason,pred=act(turn,step==0 and mode in ("greedy","box"))
            if reason=="zoom":
                item["call"]=real.add_crop(item["history"],full,"box",pred)
                if item["call"] and item["left"]:
                    pending.append(item)
                    continue
                reason,pred=("truncated" if item["call"] else "invalid_coordinates"),None
            item.update(reason=reason,pred=pred)
        active=pending
    assert not active
    result=[]
    for item in jobs:
        i=item["i"]
        t=tasks[i]
        call=item["call"]
        if call:
            call["coverage"]=real.coverage(call["rect"],t["bbox"]) if t["bbox"] else None
        correct=canonical(item["pred"],t["group"])==canonical(t["answer"],t["group"])
        result.append(dict(id=t["sample_id"],group=t["group"],mode=mode,draw=item["draw"],
                           pred=item["pred"],reason=item["reason"],correct=correct,call=call,
                           turns=item["turns"],preview_size=images[i][1].size))
    return result


def schedule(tasks):
    return [(t["sample_id"],mode,j if mode=="box" else None)
            for mode in MODES for t in tasks if mode!="box_ref" or t["bbox"]
            for j in range(G if mode=="box" else 1)]


def validate_order(rows,tasks):
    assert [(r["id"],r["mode"],r["draw"]) for r in rows]==schedule(tasks)


def atomic(path,contents):
    if path.exists():
        assert path.read_bytes()==contents
        return
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(contents)
    tmp.replace(path)


def dump(path,obj):
    atomic(path,(json.dumps(obj,indent=2)+"\n").encode())


def drive(out,splits,batch_size,generate,torch):
    """Only complete batches are checkpointed. Resume with the same plan and RNG seeds."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        for split_id,(name,tasks) in enumerate(splits.items()):
            dest=out/name
            parts=dest/"chunks"
            parts.mkdir(parents=True,exist_ok=True)
            queue=[]
            for n,start_idx in enumerate(range(0,len(tasks),batch_size)):
                batch=tasks[start_idx:start_idx+batch_size]
                path=parts/f"{n:04}.jsonl"
                queue.append((n,path,batch))
            tic=time.perf_counter()
            next_images=None
            for n,path,batch in queue:
                if path.exists():
                    validate_order(read(path),batch)
                    continue
                if next_images is None:
                    next_images=[pool.submit(prepare,t) for t in batch]
                images=[f.result() for f in next_images]
                next_images=None
                if n+1<len(queue) and not queue[n+1][1].exists():
                    next_images=[pool.submit(prepare,t) for t in queue[n+1][2]]
                seed=SEED+100000*(split_id+1)+n
                torch.manual_seed(seed)
                rows=[]
                for mode in MODES:
                    rows.extend(play_batch(batch,images,mode,generate))
                validate_order(rows,batch)
                for row in rows:
                    row.update(split=name,batch=n,batch_seed=seed if row["mode"]=="box" else None)
                atomic(path,"".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode())
                for full,view in images:
                    full.close()
                    view.close()
                if n==0 or (n+1)%5==0 or n+1==len(queue):
                    print(name,min(len(tasks),(n+1)*batch_size),"/",len(tasks),"elapsed",
                          round(time.perf_counter()-tic,1),"peak MiB",round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            raw=b"".join(p.read_bytes() for _,p,_ in queue)
            atomic(dest/"predictions.jsonl",raw)
            dump(dest/"manifest.json",dict(split=name,tasks=SPLITS[name][1],n=len(tasks),
                records=len(raw.splitlines()),sha256=sha(raw)))
            print("sealed",name,len(raw.splitlines()),sha(raw),flush=True)


def evaluate(out,batch_size):
    import torch
    import transformers
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,GenerationConfig
    begin=time.perf_counter()
    splits=data()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    path=Path(os.environ["MODEL_PATH"])
    meta=json.loads((path.parent/f"{path.name}.{real.REVISION}.json").read_text())
    assert meta["revision"]==real.REVISION and meta["repo"]=="Qwen/Qwen3-VL-4B-Instruct"
    out.mkdir(parents=True,exist_ok=True)
    conf=dict(tasks=SPLITS,scripts=scripts(),group_size=G,sampling=SAMPLING,seed=SEED,
              modes=MODES,batch_questions=batch_size,repo=meta["repo"],revision=real.REVISION,
              torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
              side=SIDE,limit=LIMIT,dtype="bfloat16",attn="sdpa",rules=[real.OPTION,real.BOX,RULE],
              tool=real.TOOLS["box"],max_tool_calls=1)
    dump(out/"config.json",conf)
    if (out/"runtime.json").exists():
        raise FileExistsError(out/"runtime.json")
    started=real.now()
    print("loading",started,flush=True)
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
                                          processor_kwargs={"padding":True},return_tensors="pt",return_dict=True)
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

    tic=time.perf_counter()
    drive(out,splits,batch_size,generate,torch)
    info=dict(start=started,end=real.now(),eval_s=round(time.perf_counter()-tic,2),
              total_s=round(time.perf_counter()-begin,2),peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
              peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))
    dump(out/"runtime.json",info)
    print("finished",info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--batch",type=int,default=12,choices=[4,8,12,16])
    args=parser.parse_args()
    os.environ["HF_HUB_OFFLINE"]="1"
    evaluate(args.output,args.batch)
