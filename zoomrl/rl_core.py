"""Single live model for sampling and differentiation. No remote model code."""
from pathlib import Path
import json,os,time,statistics
from . import real
from .vp_full import sha, start, SAMPLING, G, LIMIT, prepare, play_batch
from .environment import Result

def assign(rows,arm):
    assert len(rows)%G==0
    for i in range(0,len(rows),G):
        group=rows[i:i+G]
        assert len({r["id"] for r in group})==1 and [r["draw"] for r in group]==list(range(G))
        for r in group:
            valid=r["reason"]=="answer"
            assert valid or not r["correct"]
            r["reward"]=Result(r["pred"],valid,r["correct"],int(bool(r["call"])),r["reason"]).reward(arm)
        vals=[r["reward"] for r in group]
        mean=statistics.mean(vals)
        std=statistics.stdev(vals)
        for r in group:
            r.update(mean=mean,std=std,adv=(r["reward"]-mean)/(std+1e-4) if std else 0.,
                     length=sum(t["generated"] for t in r["turns"]))

def replay(task,pair,r):
    full,view=pair
    assert task["sample_id"]==r["id"]
    h=start(view,task["question"],"box")
    for k,t in enumerate(r["turns"]):
        if k:
            assert k==1
            c=real.add_crop(h,full,"box",r["call"]["args"])
            assert c["crop_sha256"]==r["call"]["crop_sha256"]
        assert t["generated"]==len(t["token_ids"])
        yield h,t

def encode(processor,histories,mode):
    return processor.apply_chat_template(histories,tools=None if mode=="preview" else real.TOOLS["box"],
                  tokenize=True,add_generation_prompt=True,processor_kwargs={"padding":True},
                  return_tensors="pt",return_dict=True)

def build(adapter=None,train=False):
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from peft import LoraConfig,get_peft_model,PeftModel
    path=Path(os.environ["MODEL_PATH"])
    meta=json.loads((path.parent/f"{path.name}.{real.REVISION}.json").read_text())
    assert meta["revision"]==real.REVISION and meta["repo"]=="Qwen/Qwen3-VL-4B-Instruct"
    torch.set_num_threads(3)
    torch.manual_seed(417)
    p=AutoProcessor.from_pretrained(path,local_files_only=True)
    p.tokenizer.padding_side="left"
    m=Qwen3VLForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
            device_map={"":0},attn_implementation="sdpa",use_kernels=False)
    if adapter:
        m=PeftModel.from_pretrained(m,str(adapter),is_trainable=train,local_files_only=True)
    elif train:
        names=[n for n,_ in m.named_modules() if "language_model.layers." in n
               and n.endswith(tuple(".self_attn."+k+"_proj" for k in "qkvo"))]
        assert names and len(names)==4*m.config.text_config.num_hidden_layers, names[:4]
        m=get_peft_model(m,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,lora_dropout=0.,
                                     bias="none",target_modules=sorted(names)))
    if train:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        m.print_trainable_parameters()
    return p,m.eval()

def generator(processor,model):
    import torch
    from transformers import GenerationConfig
    stop=model.generation_config.eos_token_id
    stop=stop if isinstance(stop,list) else [stop]
    pad=model.generation_config.pad_token_id

    @torch.inference_mode()
    def generate(histories,mode,limits):
        tic=time.perf_counter()
        batch=encode(processor,histories,mode)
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
        generate.seconds+=time.perf_counter()-tic
        return turns
    generate.seconds=0.
    return generate

def summary(rows):
    n=len(rows)
    return dict(n=n,ok=sum(r["correct"] for r in rows),calls=sum(bool(r["call"]) for r in rows),
        invalid=sum(r["reason"]!="answer" for r in rows),trunc=sum(r["reason"]=="truncated" for r in rows),
        visual=sum(t["visual"] for r in rows for t in r["turns"])/n,
        generated=sum(t["generated"] for r in rows for t in r["turns"])/n)

def validation(tasks,generate):
    rows=[]
    for i in range(0,len(tasks),12):
        batch=tasks[i:i+12]
        images=[prepare(t) for t in batch]
        rows.extend(play_batch(batch,images,"greedy",generate))
        for pair in images:
            for im in pair: im.close()
    return rows

def replace(path,data):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n")
    tmp.replace(path)

def fingerprint(p):
    return sha(p.read_bytes())
