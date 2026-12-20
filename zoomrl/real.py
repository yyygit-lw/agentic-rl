"""Single-card VisualProbe pilot. Do not pass private record fields to generation."""
import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
from random import Random
import re
import time

from PIL import Image
from .pilot import decode_action, REVISION
from .scenes import digest

DATA = Path("data/public-cache/real80")
MODES = ("preview", "high", "grid_ref", "box_ref", "wrong_box", "grid", "box")
LIMIT = 128
RULE = ("Answer the question with only the short answer. For numbers, use digits and keep "
        "leading zeros. For colors, use one English color word. Do not explain.")
OPTION = ("You may answer directly or call zoom once to inspect a higher-resolution crop of "
          "the original image. After the crop you must answer. ")
GRID = "Use a 3 by 3 grid. Rows go from 1 (top) to 3 (bottom), columns from 1 (left) to 3 (right). "
BOX = ("Use bbox_2d=[x1,y1,x2,y2], top-left to bottom-right, with each coordinate "
       "normalized to 0–1000 relative to the width and height of the full image. ")
TOOLS = {}
for key, props in [
    ("grid", {k:dict(type="integer",enum=[1,2,3]) for k in ("row","col")}),
    ("box", dict(bbox_2d=dict(type="array",items=dict(type="integer",minimum=0,maximum=1000),
                            minItems=4,maxItems=4)))]:
    TOOLS[key] = [{"type":"function","function":dict(name="zoom",
        description="Return a higher-resolution view of one region. "+(GRID if key=="grid" else BOX),
        parameters=dict(type="object",required=list(props),properties=props,additionalProperties=False))}]


def norm(s):
    s = s.strip().lower().rstrip(".。!").strip()
    return "gray" if s == "grey" else s


def resize(img, side):
    # Preserve aspect ratio up to rounding to Qwen's 32-pixel patches.
    size = tuple(max(32,round(d*side/max(img.size)/32)*32) for d in img.size)
    return img.resize(size, Image.Resampling.LANCZOS)


def coverage(rect, gold):
    x,y,X,Y = rect
    a,b,A,B = gold
    return max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))/((A-a)*(B-b))


def rectangle(kind,args,w,h):
    if not isinstance(args,dict):
        return None
    if kind=="grid":
        if set(args)!={"row","col"} or any(type(i)!=int or i not in (1,2,3) for i in args.values()):
            return None
        r,c = args["row"],args["col"]
        return [(c-1)*w//3,(r-1)*h//3,c*w//3,r*h//3]
    xy = args.get("bbox_2d")
    if (set(args)!={"bbox_2d"} or not isinstance(xy,list) or len(xy)!=4
            or any(type(i)!=int or not 0<=i<=1000 for i in xy)):
        return None
    x,y,X,Y = xy
    if x>=X or y>=Y:
        return None
    return [math.floor(x*w/1000),math.floor(y*h/1000),math.ceil(X*w/1000),math.ceil(Y*h/1000)]


def reference(task,mode):
    """Oracle cell or a square crop with context. Only used for forced diagnostics."""
    x,y,X,Y = task["bbox"]
    w,h = int(task["width"]),int(task["height"])
    if mode=="grid_ref":
        return dict(row=1+3*(y+Y)//(2*h),col=1+3*(x+X)//(2*w))
    if mode not in ("box_ref","wrong_box"):
        raise ValueError(mode)
    side = min(w,h,max(80,2*max(X-x,Y-y)))
    i = max(0,min(w-side,(x+X-side)//2))
    j = max(0,min(h-side,(y+Y-side)//2))
    rng = Random("real80-v1-"+task["sample_id"])
    for _ in range(100):
        if mode=="wrong_box":
            i,j = rng.randint(0,w-side),rng.randint(0,h-side)
        args = dict(bbox_2d=[i*1000//w,j*1000//h,math.ceil((i+side)*1000/w),math.ceil((j+side)*1000/h)])
        cov = coverage(rectangle("box",args,w,h),task["bbox"])
        if cov == (1 if mode=="box_ref" else 0):
            return args
    raise ValueError(task["sample_id"])


def rgb(full,rect):
    return resize(full.crop(rect),384)


def prompt(image,question,kind):
    instructions = "" if kind is None else OPTION+(GRID if kind=="grid" else BOX)
    return [{"role":"user","content":[{"type":"image","image":image},
        {"type":"text","text":instructions+RULE+"\n"+question}]}]


def add_crop(messages,full,kind,args):
    rect = rectangle(kind,args,*full.size)
    if not rect:
        return None
    tile = rgb(full,rect)
    messages.extend([{"role":"assistant","content":"","tool_calls":[{"type":"function",
                      "function":{"name":"zoom","arguments":args}}]},
                     {"role":"tool","content":[{"type":"image","image":tile}]}])
    return dict(args=args,rect=rect,crop_sha256=digest(tile.tobytes()),size=tile.size)


def get_rows():
    rows = [json.loads(line) for line in (DATA/"tasks.jsonl").read_text().splitlines()]
    assert len(rows)==len({r["sha256"] for r in rows})==80
    return rows


def load_image(row):
    path = DATA/(row["sample_id"]+".jpg")
    assert digest(path.read_bytes())==row["sha256"]
    with Image.open(path) as im:
        assert im.size==(int(row["width"]),int(row["height"])) and row["orientation"]==1
        return im.convert("RGB")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def evaluate(out):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig
    before = time.perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    path = Path(os.environ["MODEL_PATH"])
    meta = json.loads((path.parent/f"{path.name}.{REVISION}.json").read_text())
    assert meta["revision"]==REVISION and meta["repo"]=="Qwen/Qwen3-VL-4B-Instruct"
    rows = get_rows()
    out.mkdir(exist_ok=False,parents=True)
    config = dict(start=now(),repo=meta["repo"],revision=REVISION,torch=torch.__version__,
                  transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
                  method="greedy",dtype="bfloat16",batch=1,limit=LIMIT,modes=MODES,
                  script=digest(Path(__file__).read_bytes()),pilot=digest(Path("zoomrl/pilot.py").read_bytes()),
                  tasks=digest((DATA/"tasks.jsonl").read_bytes()),rules=[RULE,OPTION,GRID,BOX],tools=TOOLS)
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    p = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path,local_files_only=True,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa",
        use_kernels=False).eval()
    stop = model.generation_config.eos_token_id
    stop = stop if isinstance(stop,list) else [stop]

    @torch.inference_mode()
    def generate(history,kind,left):
        batch = p.apply_chat_template(history,tools=TOOLS.get(kind),tokenize=True,add_generation_prompt=True,
                                      return_dict=True,return_tensors="pt")
        n = batch["input_ids"].shape[1]
        visual = int((batch["input_ids"]==model.config.image_token_id).sum())
        assert batch["image_grid_thw"].shape[0] == (2 if len(history)>1 else 1)
        config = GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=left,use_cache=True,
            pad_token_id=model.generation_config.pad_token_id,eos_token_id=stop)
        ids = model.generate(**batch.to("cuda:0"),generation_config=config)[0,n:].tolist()
        eos = bool(ids) and ids[-1] in stop
        raw = p.tokenizer.decode(ids[:-1] if eos else ids,skip_special_tokens=False)
        return dict(text=raw,input_tokens=n,visual=visual,generated=len(ids),eos=eos)

    def run(full,task,mode):
        torch.cuda.synchronize()
        start = time.perf_counter()
        kind = None if mode in ("preview","high") else ("grid" if "grid" in mode else "box")
        view = resize(full,1152 if mode=="high" else 384)
        history = prompt(view,task["question"],kind)
        call = None
        if mode in ("grid_ref","box_ref","wrong_box"):
            call = add_crop(history,full,kind,reference(task,mode))
            assert call
        turns, pred, reason, left = [], None, "truncated", LIMIT
        while left:
            turn = generate(history,kind,left)
            turns.append(turn)
            left -= turn["generated"]
            if not turn["eos"]:
                break
            action = decode_action(turn["text"])
            if isinstance(action,str):
                value = norm(action)
                if re.fullmatch(r"[a-z]+|[0-9]+",value):
                    pred,reason = value,"answer"
                else:
                    reason = "bad_format"
                break
            if (not isinstance(action,dict) or set(action)!={"name","arguments"}
                    or action["name"]!="zoom" or not kind or call is not None):
                reason = "invalid_or_repeated"
                break
            call = add_crop(history,full,kind,action["arguments"])
            if call is None:
                reason = "invalid_coordinates"
                break
        torch.cuda.synchronize()
        latency = round((time.perf_counter()-start)*1000,2)
        if call:
            call["coverage"] = coverage(call["rect"],task["bbox"])
        return dict(id=task["sample_id"],mode=mode,group=task["group"],status=task["status"],
                    pred=pred,correct=pred==norm(task["answer"]),reason=reason,call=call,
                    turns=turns,latency_ms=latency,preview_size=view.size)

    img = load_image(rows[0])
    for mode in MODES:
        rec = run(img,rows[0],mode)
        print("warmup",mode,rec["turns"],flush=True)
    del img
    start = time.perf_counter()
    counts = dict.fromkeys(MODES,0)
    with (out/"predictions.jsonl").open("x",buffering=1) as f:
        for i,task in enumerate(rows,1):
            img = load_image(task)
            for mode in MODES:
                rec = run(img,task,mode)
                print(json.dumps(rec,separators=(",",":")),file=f)
                counts[mode] += int(rec["correct"])
            del img
            if i%5==0 or i==1:
                print(i,"correct",counts,"elapsed",round(time.perf_counter()-start,1),flush=True)
    info = dict(end=now(),eval_s=round(time.perf_counter()-start,2),total_s=round(time.perf_counter()-before,2),
                peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20),
                peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20),
                sha256=digest((out/"predictions.jsonl").read_bytes()))
    (out/"runtime.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("runs/real80-v1"))
    os.environ["HF_HUB_OFFLINE"]="1"
    evaluate(parser.parse_args().output)
