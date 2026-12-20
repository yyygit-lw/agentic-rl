"""Local-only ChatML records, materialized by replaying the project's zoom tool."""
import copy,hashlib,json,re
from pathlib import Path
from PIL import Image
from . import real
from .chart_open import begin
from .vp_data import read,save,sha

ROOT=Path("data/public-cache/chart_sft_v1")
def file_sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def safe(root,relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError("non-local image")
    return p

def view_path(im):
    key=sha(f"{im.width},{im.height}:".encode()+im.tobytes())
    return f"views/{key[:2]}/{key}.png"

def persist(root,im):
    rel=view_path(im)
    p=root/rel
    if not p.exists():
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix(".tmp")
        im.save(tmp,format="PNG",compress_level=2)
        tmp.replace(p)
    return rel

def make_record(root,t,full,write=True):
    view=real.resize(full,384)
    history=begin(view,t["question"],"box")
    for args in t["boxes"]:
        if not real.add_crop(history,full,"box",dict(bbox_2d=args)):
            raise ValueError("invalid zoom")
    history.append(dict(role="assistant",content=t["answer"]))
    for msg in history:
        if not isinstance(msg["content"],list):continue
        for part in msg["content"]:
            if part["type"]=="image":
                im=part["image"]
                part["image"]=persist(root,im) if write else view_path(im)
    return dict(id=t["id"],tools=real.TOOLS["box"],messages=history)

def load_messages(row,root=ROOT):
    messages=copy.deepcopy(row["messages"])
    for msg in messages:
        if not isinstance(msg["content"],list):continue
        for part in msg["content"]:
            if part["type"]=="image":
                rel=part["image"]
                with Image.open(safe(root,rel)) as im:img=im.convert("RGB")
                if rel!=view_path(img):raise ValueError("image digest mismatch")
                part["image"]=img
    return messages

def targets(ids,tok,messages):
    """Mask system, user, tools, images and chat headers. Include assistant EOS."""
    header=tok.encode("<|im_start|>assistant\n",add_special_tokens=False)
    stop=tok.convert_tokens_to_ids("<|im_end|>")
    starts=[i+len(header) for i,x in enumerate(ids) if x==header[0] and ids[i:i+len(header)]==header]
    replies=[m for m in messages if m["role"]=="assistant"]
    if len(starts)!=len(replies):raise ValueError("assistant span mismatch")
    labels=[-100]*len(ids)
    lengths=[]
    for s,msg in zip(starts,replies):
        e=ids.index(stop,s)
        text=tok.decode(ids[s:e],skip_special_tokens=False)
        if "tool_calls" in msg:
            if real.decode_action(text)!=msg["tool_calls"][0]["function"]:
                raise ValueError(("tool round-trip mismatch",text[:200]))
        elif text.strip()!=msg["content"]:raise ValueError("answer mismatch")
        labels[s:e+1]=ids[s:e+1]
        lengths.append(e+1-s)
    return labels,lengths

def encode_record(processor,row,root=ROOT):
    import torch
    msgs=load_messages(row,root)
    if row["tools"]!=real.TOOLS["box"]:raise ValueError("unexpected tool")
    batch=processor.apply_chat_template(msgs,tools=row["tools"],tokenize=True,add_generation_prompt=False,
            return_tensors="pt",return_dict=True)
    labels,lengths=targets(batch["input_ids"][0].tolist(),processor.tokenizer,msgs)
    if batch["image_grid_thw"].shape[0]!=len(lengths):raise ValueError("wrong image count")
    if sum(lengths)>128:raise ValueError("generated token budget exceeded")
    batch["labels"]=torch.tensor([labels],dtype=torch.long)
    return batch

class ChartSFT:
    """Each item is one complete, variable-length batch of size one."""
    def __init__(self,processor,split="train",root=ROOT):
        if split not in ("train","dev","test"):raise ValueError(split)
        self.processor,self.root=processor,Path(root)
        self.rows=read(self.root/(split+".jsonl"))
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):return encode_record(self.processor,self.rows[i],self.root)
