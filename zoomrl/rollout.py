"""Four fresh trajectories per train question. Greedy controls never enter a group."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import time

from PIL import Image
from . import real

DATA = Path("data/public-cache/roll40")
RUN = Path("runs/roll40-v1")
SAMPLE = "1df91e81371671d9b62fa1aaf4d600406772c095ce2d22d945d48da0cbbdcba2"
G = 4
SEED = 20261216
SAMPLING = dict(do_sample=True, temperature=0.8, top_p=0.95, top_k=0)
CONTROLS = ("preview","box_ref")
MODULES = ("rollout","real","pilot","scenes","environment")


def fingerprints():
    return {name: real.digest(Path(f"zoomrl/{name}.py").read_bytes()) for name in MODULES}


def schedule(i):
    return [("box",j,SEED+i*G+j) for j in range(G)] + [(m,None,None) for m in CONTROLS]


def get_rows():
    payload = (DATA/"tasks.jsonl").read_bytes()
    assert real.digest(payload)==SAMPLE, "Unrecognized sample"
    rows = list(map(json.loads,payload.splitlines()))
    old = real.get_rows()
    for k in ("sample_id","sha256"):
        keys = {row[k] for row in rows}
        assert len(keys)==len(rows)==40 and keys.isdisjoint(row[k] for row in old)
    assert Counter((r["group"],r["source_difficulty"]) for r in rows)=={
        (k,d):n for k in ("color","digits") for d,n in (("easy",5),("medium",10),("hard",5))}
    return rows


def load_image(row):
    path = DATA/(row["sample_id"]+".jpg")
    assert real.digest(path.read_bytes())==row["sha256"]
    with Image.open(path) as im:
        assert im.size==(int(row["width"]),int(row["height"]))
        assert im.getexif().get(274,1)==row["orientation"]==1
        return im.convert("RGB")


def play(full,task,mode,generate):
    """Only the preview, question, tool description and observed crop go to generate."""
    assert mode in ("box",*CONTROLS)
    view = real.resize(full,384)
    kind = None if mode=="preview" else "box"
    history = real.prompt(view,task["question"],kind)
    call = None
    if mode=="box_ref":
        call = real.add_crop(history,full,kind,real.reference(task,mode))
        assert call
    turns, pred, reason, left = [], None, "truncated", real.LIMIT
    while left:
        turn = generate(history,kind,left,mode=="box")
        assert 0 < turn["generated"] <= left
        turns.append(turn)
        left -= turn["generated"]
        if not turn["eos"]:
            break
        action = real.decode_action(turn["text"])
        if isinstance(action,str):
            value = real.norm(action)
            if re.fullmatch(r"[a-z]+|[0-9]+",value):
                pred,reason = value,"answer"
            else:
                reason = "bad_format"
            break
        if (not isinstance(action,dict) or set(action)!={"name","arguments"}
                or action["name"]!="zoom" or not kind or call is not None):
            reason = "invalid_or_repeated"
            break
        call = real.add_crop(history,full,kind,action["arguments"])
        if call is None:
            reason = "invalid_coordinates"
            break
    if call:
        call["coverage"] = real.coverage(call["rect"],task["bbox"])
    return dict(id=task["sample_id"],mode=mode,group=task["group"],status=task["status"],
                pred=pred,correct=pred==real.norm(task["answer"]),reason=reason,call=call,
                turns=turns,preview_size=view.size)


def check():
    rows = get_rows()
    for row in rows:
        with load_image(row) as full:
            crop = real.add_crop([],full,"box",real.reference(row,"box_ref"))
            assert real.coverage(crop["rect"],row["bbox"])==1
    print(f"Verified {len(rows)} disjoint images, reference crops and strata. No model loaded.")


def evaluate(out):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig
    before = time.perf_counter()
    rows = get_rows()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    path = Path(os.environ["MODEL_PATH"])
    meta = json.loads((path.parent/f"{path.name}.{real.REVISION}.json").read_text())
    assert meta["revision"]==real.REVISION and meta["repo"]=="Qwen/Qwen3-VL-4B-Instruct"
    out.mkdir(exist_ok=False,parents=True)
    config = dict(start=real.now(),repo=meta["repo"],revision=real.REVISION,torch=torch.__version__,
                  transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  sampling=SAMPLING,group_size=G,seed=SEED,controls=CONTROLS,control_decoding="greedy",
                  dtype="bfloat16",batch=1,limit=real.LIMIT,max_tool_calls=1,scripts=fingerprints(),
                  tasks=SAMPLE,rules=[real.RULE,real.OPTION,real.BOX],tools=real.TOOLS["box"])
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path,local_files_only=True,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",
        use_kernels=False).eval()
    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop,list) else [stop]

    @torch.inference_mode()
    def generate(history,kind,left,sample):
        batch = processor.apply_chat_template(history,tools=real.TOOLS.get(kind),tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt")
        n = batch["input_ids"].shape[1]
        visual = int((batch["input_ids"]==model.config.image_token_id).sum())
        assert batch["image_grid_thw"].shape[0] == (2 if len(history)>1 else 1)
        settings = SAMPLING if sample else dict(do_sample=False)
        cfg = GenerationConfig(**settings,num_beams=1,max_new_tokens=left,use_cache=True,
            pad_token_id=model.generation_config.pad_token_id,eos_token_id=stop)
        ids = model.generate(**batch.to("cuda:0"),generation_config=cfg)[0,n:].tolist()
        eos = bool(ids) and ids[-1] in stop
        raw = processor.tokenizer.decode(ids[:-1] if eos else ids,skip_special_tokens=False)
        return dict(text=raw,input_tokens=n,visual=visual,generated=len(ids),eos=eos)

    with load_image(rows[0]) as img:
        play(img,rows[0],"box",generate)
    print("Warmup complete",flush=True)
    start = time.perf_counter()
    counts = Counter()
    with (out/"predictions.jsonl").open("x",buffering=1) as f:
        for i,task in enumerate(rows):
            with load_image(task) as img:
                for mode,draw,seed in schedule(i):
                    if seed is not None:
                        torch.manual_seed(seed)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    rec = play(img,task,mode,generate)
                    torch.cuda.synchronize()
                    rec.update(draw=draw,seed=seed,latency_ms=round((time.perf_counter()-t)*1000,2))
                    print(json.dumps(rec,separators=(",",":")),file=f)
                    counts[mode] += int(rec["correct"])
            print(i+1,"correct",dict(counts),"elapsed",round(time.perf_counter()-start,1),flush=True)
    info = dict(end=real.now(),eval_s=round(time.perf_counter()-start,2),total_s=round(time.perf_counter()-before,2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                sha256=real.digest((out/"predictions.jsonl").read_bytes()))
    (out/"runtime.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=RUN)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"]="1"
    check() if args.check else evaluate(args.output)
