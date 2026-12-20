"""Frozen Qwen on chart_sft_v1 dev. No adapter, fitting or test-set evaluation."""
import json
import re
import time
from pathlib import Path

from PIL import Image
from . import real
from .chart_eval import report
from .chart_open import LIMIT,begin,generate_open,rollout,visual_tokens
from .rl_core import build,replace
from .sft_io import ROOT,file_sha,read,view_path

OUT=Path("runs/sft-base-dev")
DEV_SHA="3746dd3c886b9a69e7c8bca2efe4d29bee4825bef6dae3cedb33fbea8f411947"
MANIFEST="06830aa8146f478e7ce0bd71a953ff121c9c5612f3758c003cdc0933a982c231"
BATCH=12
ARMS=("preview","greedy","given2")

def load(p):
    return json.loads(p.read_bytes())

def tasks():
    assert file_sha(ROOT/"manifest.json")==MANIFEST
    info=load(ROOT/"manifest.json")
    assert file_sha(ROOT/"dev.jsonl")==info["sha256"]["dev"]==DEV_SHA
    assert file_sha(ROOT/"sources.jsonl")==info["sha256"]["sources"]
    sources={t["source"]:t for t in read(ROOT/"sources.jsonl") if t["split"]=="dev"}
    result=[]
    for row in read(ROOT/"dev.jsonl"):
        key=row["id"]
        assert re.fullmatch(r"two_col_\d+_\d+",key)
        name=key.rsplit("_",1)[0]
        m=row["messages"]
        part=m[0]["content"]
        question=part[1]["text"].rsplit("\n",1)[-1]
        assert m[:1]==begin(part[0]["image"],question,"greedy")
        assert row["tools"]==real.TOOLS["box"]
        refs=[z["tool_calls"][0]["function"]["arguments"]["bbox_2d"] for z in m if "tool_calls" in z]
        group="count" if not refs else "digits"
        assert m[-1]["role"]=="assistant" and m[-1]["content"].isdigit()
        result.append(dict(sample_id=key,source=name,preview=part[0]["image"],sha=sources[name]["sha256"],
            question=question,answer=m[-1]["content"],group=group,refs=refs))
    assert len({t["sample_id"] for t in result})==len(result)==888
    assert len({t["source"] for t in result})==len(sources)==214
    assert sum(len(t["refs"])==2 for t in result)==607
    return result

def prepare(t):
    path=ROOT/"sources"/(t["source"]+".png")
    assert t["sha"]==file_sha(path)
    with Image.open(path) as img:full=img.convert("RGB")
    view=real.resize(full,384)
    assert view_path(view)==t["preview"]
    return full,view

def setting():
    files="sft_baseline sft_io chart_open chart_eval rl_core vp_calibrate real vp_data vp_verify pilot"
    return dict(code={name:file_sha(Path("zoomrl")/(name+".py")) for name in files.split()},
                split="dev",data=DEV_SHA,model="Qwen/Qwen3-VL-4B-Instruct",revision=real.REVISION,
                adapter=None,precision="bf16",decoding="greedy",limit=LIMIT,batch=BATCH,arms=list(ARMS),
                given2="only two-reference tasks; scripted first two actions charged to budget, then free",
                score="normalized exact; number words normalized for bar counting; invalid wrong")

def given_two(generate,tok,items):
    """Diagnostic only. Inject the first two reference actions without answer text."""
    state=0
    def call(histories,mode,limits):
        nonlocal state
        if state>=2:return generate(histories,mode,limits)
        assert len(histories)==len(items)
        outputs=[]
        for h,t,budget in zip(histories,items,limits):
            assert len(h)==1+2*state and h[0]["content"][1]["text"].endswith("\n"+t["question"])
            args={"bbox_2d":t["refs"][state]}
            text="<tool_call>\n"+json.dumps(dict(name="zoom",arguments=args))+"\n</tool_call>"
            ids=tok.encode(text,add_special_tokens=False)+[tok.convert_tokens_to_ids("<|im_end|>")]
            assert len(ids)<budget and real.decode_action(text)["arguments"]==args
            v=sum(visual_tokens(*p["image"].size) for m in h if isinstance(m["content"],list)
                  for p in m["content"] if p["type"]=="image")
            outputs.append(dict(text=text,input_tokens=None,visual=v,generated=len(ids),eos=True,
                                token_ids=ids,scripted=True))
        state+=1
        return outputs
    return call

def run(items,arm,gen,tok):
    mode="preview" if arm=="preview" else "greedy"
    images=[prepare(t) for t in items]
    try:
        policy=given_two(gen,tok,items) if arm=="given2" else gen
        clean=[{k:t[k] for k in ("sample_id","question","group","answer")} for t in items]
        rows=rollout(clean,images,mode,policy)
    finally:
        for pair in images:
            for img in pair:img.close()
    assert len(rows)==len(items)
    return rows

def main():
    import torch,transformers
    assert __debug__
    dataset=tasks()
    OUT.mkdir(exist_ok=True)
    protocol=setting()
    lock=OUT/"protocol.json"
    if lock.exists():assert load(lock)["setting"]==protocol
    else:replace(lock,dict(setting=protocol,start=real.now(),torch=torch.__version__,
                           transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0)))
    digest=file_sha(lock)
    print("BASE",real.now(),digest,len(dataset),flush=True)
    gen=None
    for arm in ARMS:
        selected=[t for t in dataset if len(t["refs"])==2 or arm!="given2"]
        path=OUT/arm
        path.mkdir(exist_ok=True)
        start=time.monotonic()
        rows=[]
        for i in range(0,len(selected),BATCH):
            chunk=selected[i:i+BATCH]
            f=path/f"{i:04d}.json"
            if not f.exists():
                if gen is None:
                    processor,model=build()
                    gen=generate_open(processor,model)
                    print("READY",real.now(),flush=True)
                torch.manual_seed(402000+i)
                batch=run(chunk,arm,gen,processor.tokenizer)
                replace(f,dict(protocol=digest,arm=arm,rows=batch,at=real.now()))
            doc=load(f)
            assert doc["protocol"]==digest and doc["arm"]==arm
            assert [r["id"] for r in doc["rows"]]==[t["sample_id"] for t in chunk]
            rows.extend(doc["rows"])
            if not i or len(rows)%120==0:
                print("STEP",arm,len(rows),len(selected),report(rows),real.now(),flush=True)
        dest=OUT/(arm+".json")
        key=dict(protocol=digest,arm=arm,info=report(rows),rows=rows)
        if dest.exists():assert load(dest)==key
        else:replace(dest,key)
        print("DONE",arm,key["info"],round(time.monotonic()-start,1),file_sha(dest),real.now(),flush=True)
    print("COMPLETE",real.now(),flush=True)

if __name__=="__main__":main()
