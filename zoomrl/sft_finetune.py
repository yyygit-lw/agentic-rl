"""Single-pass chart SFT. Only q/k/v/o LoRA parameters in the language model are trainable."""
import argparse
from collections import Counter
import json,math,os,time
from pathlib import Path

from . import real
from .sft_io import ROOT,file_sha,read,targets,load_messages,encode_record
from .sft_baseline import load,setting,MANIFEST
from .rl_core import build,replace

OUT=Path("runs/sft-v1")
N=15445
BATCH=16
STEPS=math.ceil(N/BATCH)
WARM=30
PEAK=5e-5
SEED=20261218

def lr_at(step):
    if not 1<=step<=STEPS:raise ValueError(step)
    if step<=WARM:return PEAK*step/WARM
    return PEAK*(.1+.9*(1+math.cos(math.pi*(step-WARM)/(STEPS-WARM)))/2)

def span_weights(labels,lengths):
    """Mean NLL per trajectory. Split mass equally between actions and the final answer."""
    idx=[j for j,x in enumerate(labels) if x!=-100]
    assert idx and idx[0]>0 and sum(lengths)==len(idx)<=128
    ans=lengths[-1]
    calls=len(idx)-ans
    w=([.5/calls]*calls+[.5/ans]*ans) if calls else [1/ans]*ans
    assert abs(sum(w)-1)<1.e-5
    return [i-1 for i in idx],[labels[i] for i in idx],w,calls

def collate(p,rows):
    import torch
    msgs=[load_messages(r) for r in rows]
    if any(r["tools"]!=real.TOOLS["box"] for r in rows):raise ValueError("tool mismatch")
    inputs=p.apply_chat_template(msgs,tools=real.TOOLS["box"],tokenize=True,add_generation_prompt=False,
             processor_kwargs={"padding":True},return_tensors="pt",return_dict=True)
    which=[];pos=[];gold=[];weights=[];is_call=[]
    for j,m in enumerate(msgs):
        ids=inputs["input_ids"][j].tolist()
        labels,lengths=targets(ids,p.tokenizer,m)
        assert len(lengths)==1+sum("tool_calls" in z for z in m)
        at,answers,w,count=span_weights(labels,lengths)
        which.extend([j]*len(at));pos.extend(at);gold.extend(answers);weights.extend(w)
        is_call.extend([True]*count+[False]*(len(at)-count))
    assert len(inputs["image_grid_thw"])==sum(1+sum("tool_calls" in z for z in r["messages"]) for r in rows)
    assert inputs["input_ids"].shape[1]<=896
    indices=torch.tensor([which,pos],dtype=torch.long)
    assert (inputs["attention_mask"][indices[0],indices[1]]==1).all()
    return (dict(inputs),indices,torch.tensor(gold),torch.tensor(weights,dtype=torch.float32),
            torch.tensor(is_call,dtype=torch.bool),[r["id"] for r in rows])

class Collator:
    def __init__(self,p):self.processor=p
    def __call__(self,rows):return collate(self.processor,rows)

def put(pack):
    features,idx,y,w,a,ids=pack
    return ({k:v.to("cuda",non_blocking=True) for k,v in features.items()},
            *(x.to("cuda",non_blocking=True) for x in (idx,y,w,a)),ids)

def selected_logits(m,f,idx):
    # Same multimodal backbone as regular generation. Project only supervised positions.
    core=m.get_base_model()
    h=core.model(**f,use_cache=False)[0]
    return core.lm_head(h[idx[0],idx[1]])

def check(p,m,rows):
    import torch
    chosen={}
    for r in rows:
        chosen.setdefault(sum("tool_calls" in z for z in r["messages"]),r)
        if len(chosen)==3:break
    mix=[chosen[n] for n in (0,1,2)]
    pack=collate(p,mix)
    f,idx,y,w,a,ids=pack
    counts=[]
    for j,r in enumerate(mix):
        ref=encode_record(p,r)
        keep=f["attention_mask"][j].bool()
        assert torch.equal(f["input_ids"][j,keep],ref["input_ids"][0])
        labels=ref["labels"][0]
        mask=idx[0]==j
        assert torch.equal(labels[labels!=-100],y[mask])
        assert torch.equal(torch.where(labels!=-100)[0],idx[1,mask]+1-int((~keep).sum()))
        counts.append(int(mask.sum()))
    # Compare the sparse projection to the stock Qwen forward on a two-call record.
    single=put(collate(p,[mix[-1]]))
    x,indices=single[:2]
    m.eval()
    with torch.no_grad():
        end=int(indices[1,-1])
        keep=x["input_ids"].shape[1]-end
        expect=m(**x,use_cache=False,logits_to_keep=keep).logits[0,0,:].float()
        actual=selected_logits(m,x,indices)[-1,:].float()
        err=float((expect-actual).abs().max())
        assert err<=.5 and int(expect.argmax())==int(actual.argmax()),err
    print("CHECK",ids,"targets",counts,"last_logit_max_error",err,real.now(),flush=True)
    return dict(ids=ids,supervised=counts,max_error=err)

def protocol(micro):
    import torch,peft,transformers
    assert file_sha(ROOT/"manifest.json")==MANIFEST
    assert file_sha(ROOT/"train.jsonl")==load(ROOT/"manifest.json")["sha256"]["train"]
    assert setting()==load(Path("runs/sft-base-dev/protocol.json"))["setting"]
    return dict(base=setting(),train=file_sha(ROOT/"train.jsonl"),seed=SEED,examples=N,steps=STEPS,
                batch=BATCH,micro=micro,epochs=1,order="fixed shuffled train.jsonl, once",
                lr=PEAK,warmup=WARM,schedule="linear warmup, cosine to 0.1x",
                optimizer="AdamW betas=(0.9,0.999) eps=1e-8 weight_decay=0",clip=1.,
                rank=16,alpha=32,dropout=0.,targets="language qkvo",
                objective="per row: mean action CE and mean answer CE weighted equally; direct is all answer",
                code=file_sha(Path(__file__)),torch=torch.__version__,transformers=transformers.__version__,
                peft=peft.__version__,device=torch.cuda.get_device_name(0))

def save(m,opt,step,digest,pre):
    import torch
    path=OUT/f"s{step:04d}"
    path.mkdir(exist_ok=True)
    m.save_pretrained(path,safe_serialization=True,save_embedding_layers=False)
    prev=OUT/"last.json"
    name="optim1.pt" if prev.exists() and load(prev)["optimizer"]=="optim0.pt" else "optim0.pt"
    tmp=OUT/"optim.part"
    torch.save(dict(step=step,state=opt.state_dict()),tmp)
    tmp.replace(OUT/name)
    meta=dict(step=step,seen=min(N,step*BATCH),adapter=path.name,
              hash=file_sha(path/"adapter_model.safetensors"),config=file_sha(path/"adapter_config.json"),
              optimizer=name,opt_hash=file_sha(OUT/name),protocol=digest,preflight=pre,at=real.now())
    replace(path/"step.json",meta)
    replace(prev,meta)
    print("SAVED",step,meta["seen"],meta["hash"],real.now(),flush=True)

def main():
    import torch
    from torch.nn.functional import cross_entropy
    parser=argparse.ArgumentParser()
    parser.add_argument("--micro",type=int,default=8,choices=(1,2,4,8))
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--stop",type=int,default=STEPS)
    args=parser.parse_args()
    assert __debug__ and 1<=args.stop<=STEPS
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    rows=read(ROOT/"train.jsonl")
    assert len(rows)==len({r["id"] for r in rows})==N
    cfg=protocol(args.micro)
    OUT.mkdir(parents=True,exist_ok=args.resume)
    (OUT/"metrics").mkdir(exist_ok=True)
    lock=OUT/"protocol.json"
    if lock.exists():assert load(lock)["config"]==cfg
    else:replace(lock,dict(config=cfg,at=real.now()))
    digest=file_sha(lock)
    prev=0;adapter=None
    if (OUT/"last.json").exists():
        assert args.resume
        last=load(OUT/"last.json")
        prev=last["step"]
        adapter=OUT/last["adapter"]
        assert last["protocol"]==digest and file_sha(adapter/"adapter_model.safetensors")==last["hash"]
        assert file_sha(adapter/"adapter_config.json")==last["config"]
        assert file_sha(OUT/last["optimizer"])==last["opt_hash"]
        if prev==STEPS:
            print("COMPLETE",prev,real.now(),flush=True)
            return
    assert prev<args.stop
    print("START",prev,args.stop,digest,real.now(),flush=True)
    p,m=build(adapter,train=True)
    trainable={n:v for n,v in m.named_parameters() if v.requires_grad}
    assert trainable and all(".language_model.layers." in n and ".self_attn." in n and
        (".lora_A." in n or ".lora_B." in n) for n in trainable)
    assert len(trainable)==8*m.config.text_config.num_hidden_layers
    params=list(trainable.values())
    print("TRAINABLE",len(params),sum(x.numel() for x in params),flush=True)
    opt=torch.optim.AdamW(params,lr=PEAK,weight_decay=0.)
    if prev:
        state=torch.load(OUT/last["optimizer"],map_location="cpu",weights_only=True)
        assert state["step"]==prev
        opt.load_state_dict(state["state"])
        del state
    pre=check(p,m,rows)
    train_rows=rows[prev*BATCH:args.stop*BATCH]
    loader=torch.utils.data.DataLoader(train_rows,batch_size=args.micro,shuffle=False,
            collate_fn=Collator(p),num_workers=2,prefetch_factor=2,pin_memory=True,
            generator=torch.Generator().manual_seed(SEED))
    it=iter(loader)
    m.train()
    start=time.monotonic()
    for step in range(prev+1,args.stop+1):
        torch.manual_seed(SEED+step)
        lr=lr_at(step)
        for group in opt.param_groups:group["lr"]=lr
        opt.zero_grad(set_to_none=True)
        ids=[];n=min(BATCH,N-(step-1)*BATCH)
        losses=torch.zeros(5,device="cuda",dtype=torch.float32)
        for _ in range(math.ceil(n/args.micro)):
            f,idx,y,w,is_action,keys=put(next(it))
            ids.extend(keys)
            logits=selected_logits(m,f,idx)
            ce=cross_entropy(logits.float(),y,reduction="none")
            loss=(ce*w).sum()/n
            with torch.no_grad():
                losses+=torch.stack((loss,(ce*is_action).sum(),is_action.sum(),
                                      (ce*~is_action).sum(),(~is_action).sum()))
            loss.backward()
            del logits,loss,ce,f
        assert ids==[r["id"] for r in rows[(step-1)*BATCH:step*BATCH]]
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        assert norm>0 and bool(torch.isfinite(losses).all())
        opt.step()
        torch.cuda.synchronize()
        val,tool,nt,answer,na=losses.tolist()
        elapsed=time.monotonic()-start
        metric=dict(step=step,at=real.now(),ids=ids,lr=lr,grad=norm,loss=val,
                    action_tokens=int(nt),answer_tokens=int(na),action_nll=tool/max(1,nt),answer_nll=answer/na,
                    seconds_per_step=elapsed/(step-prev),peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
        replace(OUT/"metrics"/f"{step:04d}.json",metric)
        if step<=3 or step%20==0 or step==args.stop:
            print("STEP",step,"seen",min(step*BATCH,N),"loss",round(val,4),"grad",round(norm,3),
                  "sec/step",round(metric["seconds_per_step"],3),"MiB",metric["peak_mib"],real.now(),flush=True)
        if step in (1,50,args.stop) or step%100==0:save(m,opt,step,digest,pre)
    assert next(it,None) is None
    if args.stop==STEPS:print("COMPLETE",STEPS,real.now(),flush=True)

if __name__=="__main__":main()
