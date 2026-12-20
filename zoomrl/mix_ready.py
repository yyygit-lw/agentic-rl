"""Qwen training input for chart_mix_v2, with a non-updating end-to-end gradient check."""
from .mix_check import locked
from .mix_index import ROOT, read, file_sha
from .sft_io import load_messages, encode_record, targets
from .sft_finetune import span_weights, selected_logits, put
from .rl_core import build
from .vp_data import save
from . import real

class MixCollator:
    def __init__(self,processor):
        self.processor=processor

    def __call__(self,rows):
        import torch
        p=self.processor
        msgs=[load_messages(r,ROOT) for r in rows]
        assert all(r["tools"]==real.TOOLS["box"] for r in rows)
        b=p.apply_chat_template(msgs,tools=real.TOOLS["box"],tokenize=True,add_generation_prompt=False,
                                processor_kwargs={"padding":True},return_tensors="pt",return_dict=True)
        assert b["input_ids"].shape[-1]<=1024
        batch=[];positions=[];labels=[];weights=[];tools=[]
        for j,m in enumerate(msgs):
            y,stages=targets(b["input_ids"][j].tolist(),p.tokenizer,m)
            idx,t,w,n=span_weights(y,stages)
            batch.extend([j]*len(idx));positions.extend(idx);labels.extend(t);weights.extend(w)
            tools.extend(k<n for k in range(len(t)))
        ix=torch.tensor([batch,positions],dtype=torch.long)
        assert (b["attention_mask"][ix[0],ix[1]]==1).all()
        assert len(b["image_grid_thw"])==sum(1+sum("tool_calls" in a for a in m) for m in msgs)
        return (dict(b),ix,torch.tensor(labels),torch.tensor(weights,dtype=torch.float32),
                torch.tensor(tools,dtype=torch.bool),[r["id"] for r in rows])

def main():
    import torch
    from torch.nn.functional import cross_entropy
    m=locked()
    encoded,=read(ROOT/"encoding.jsonl")
    assert m["files"]["train"]==encoded["training"]
    assert max(r["sequence_max"] for r in encoded["groups"].values())<=1024
    evidence={q["id"]:q for q in read(ROOT/"private/train.jsonl")}
    sample={}
    for r in read(ROOT/"train.jsonl"):
        q=evidence[r["id"]]
        if q["op"]=="rank_label" and not q["answer"].isalpha():continue
        sample.setdefault(q["op"],r)
    p,model=build(train=True)
    collate=MixCollator(p)
    model.train();model.zero_grad(set_to_none=True)
    checks=[]
    for key in ("compare","rank_label","color","legend","sum","series","native_read","lookup"):
        row=sample[key]
        pack=collate([row])
        ref=encode_record(p,row,ROOT)
        assert torch.equal(pack[0]["input_ids"],ref["input_ids"])
        assert torch.equal(pack[2],ref["labels"][ref["labels"]!=-100])
        assert abs(pack[3].sum().item()-1)<1e-5
        f,ix,y,w,a,ids=put(pack)
        loss=(cross_entropy(selected_logits(model,f,ix).float(),y,reduction="none")*w).sum()
        assert torch.isfinite(loss)
        (loss/8).backward()
        checks.append(dict(id=ids[0],op=key,action=int(a.sum()),final=int((~a).sum()),loss=float(loss.detach())))
        print("PASS",checks[-1],flush=True)
    mixed=[sample[k] for k in ("compare","legend","sum","lookup")]
    f,ix,y,w,a,ids=collate(mixed)
    for j,r in enumerate(mixed):
        ref=encode_record(p,r,ROOT)
        assert torch.equal(f["input_ids"][j,f["attention_mask"][j].bool()],ref["input_ids"][0])
        assert torch.equal(y[ix[0]==j],ref["labels"][ref["labels"]!=-100])
    params=[v for v in model.parameters() if v.requires_grad]
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    assert norm>0
    model.zero_grad(set_to_none=True)
    record=dict(manifest=file_sha(ROOT/"manifest.jsonl"),encoding=file_sha(ROOT/"encoding.jsonl"),
                checks=checks,gradient=norm,trainable=sum(v.numel() for v in params),optimizer_steps=0)
    print("GRADIENT",norm,"UPDATES",0,"SAVED",save(ROOT/"preflight.jsonl",[record]),flush=True)

if __name__=="__main__":
    main()
