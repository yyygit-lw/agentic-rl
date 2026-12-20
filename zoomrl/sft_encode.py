"""CPU-only validation with the local Qwen processor. Never load model weights."""
import json,os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from .sft_io import ROOT,encode_record,file_sha,read
from .sft_build import SPLITS
from .vp_data import save

def init():
    global processor
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    processor=AutoProcessor.from_pretrained(os.environ["MODEL_PATH"],local_files_only=True)

def validate(row):
    b=encode_record(processor,row)
    mask=b["labels"]!=-100
    if not mask.any() or not (b["labels"][mask]==b["input_ids"][mask]).all():raise ValueError(row["id"])
    return (len(b["image_grid_thw"])-1,int(mask.sum()),int(b["input_ids"].shape[-1]))

def main():
    checked={}
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for s in SPLITS:
            path=ROOT/(s+".jsonl")
            rows=read(path)
            groups=defaultdict(list)
            for i,(n,target,seq) in enumerate(pool.map(validate,rows,chunksize=32),1):
                groups[n].append((target,seq))
                if i%1000==0:print(s,i,flush=True)
            checked[s]=dict(sha256=file_sha(path),episodes=len(rows),
                calls={str(n):dict(episodes=len(pairs),target_min=min(x for x,_ in pairs),
                    target_max=max(x for x,_ in pairs),sequence_max=max(y for _,y in pairs))
                    for n,pairs in sorted(groups.items())})
            print(s,checked[s],flush=True)
    save(ROOT/"encoding.jsonl",[checked])
    print("ENCODED",file_sha(ROOT/"encoding.jsonl"),flush=True)

if __name__=="__main__":main()
