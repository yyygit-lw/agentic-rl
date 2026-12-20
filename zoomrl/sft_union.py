"""Paired dev diagnostic. One union of two reference boxes, then the same open policy."""
import time
from .sft_baseline import (OUT,BATCH,load,setting,tasks,prepare,real,replace,
                           build,generate_open,rollout,report,file_sha,Path,visual_tokens)
import json

def union(boxes):
    assert len(boxes)==2
    return [f(x) for x,f in zip(zip(*boxes),(min,min,max,max))]

def inject_union(gen,tok,items):
    first=True
    def call(histories,mode,limits):
        nonlocal first
        if not first:return gen(histories,mode,limits)
        first=False
        assert len(histories)==len(items)
        out=[]
        for h,t,budget in zip(histories,items,limits):
            assert len(h)==1 and h[0]["content"][1]["text"].endswith("\n"+t["question"])
            box=union(t["refs"])
            text="<tool_call>\n"+json.dumps(dict(name="zoom",arguments={"bbox_2d":box}))+"\n</tool_call>"
            ids=tok.encode(text,add_special_tokens=False)+[tok.convert_tokens_to_ids("<|im_end|>")]
            assert len(ids)<budget
            out.append(dict(text=text,generated=len(ids),token_ids=ids,input_tokens=None,
                visual=visual_tokens(*h[0]["content"][0]["image"].size),eos=True,scripted=True))
        return out
    return call

def main():
    import torch
    assert __debug__
    assert setting()==load(OUT/"protocol.json")["setting"]
    items=[t for t in tasks() if len(t["refs"])==2]
    assert len(items)==607
    arm="union"
    key=dict(protocol=file_sha(OUT/"protocol.json"),arm=arm,code=file_sha(Path(__file__)),
             rule="inject the bounding union of two reference crops, charge its tokens, then allow free response")
    path=OUT/arm
    path.mkdir(exist_ok=True)
    dest=OUT/"union.json"
    start=time.monotonic()
    print("START",real.now(),key,flush=True)
    processor,model=build()
    gen=generate_open(processor,model)
    rows=[]
    for i in range(0,len(items),BATCH):
        chunk=items[i:i+BATCH]
        f=path/f"{i:04d}.json"
        if not f.exists():
            torch.manual_seed(402000+i)
            images=[prepare(t) for t in chunk]
            try:
                clean=[{k:t[k] for k in ("sample_id","question","group","answer")} for t in chunk]
                batch=rollout(clean,images,"greedy",inject_union(gen,processor.tokenizer,chunk))
                replace(f,dict(key=key,rows=batch))
            finally:
                for pair in images:
                    for img in pair:img.close()
        doc=load(f)
        assert doc["key"]==key and [r["id"] for r in doc["rows"]]==[t["sample_id"] for t in chunk]
        rows.extend(doc["rows"])
        if not i or len(rows)%120==0:print("STEP",len(rows),report(rows),real.now(),flush=True)
    data=dict(**key,info=report(rows),rows=rows)
    if dest.exists():assert load(dest)==data
    else:replace(dest,data)
    print("DONE",report(rows),round(time.monotonic()-start,1),file_sha(dest),real.now(),flush=True)

if __name__=="__main__":main()
