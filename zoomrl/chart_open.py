"""Repeat full-image zoom as chosen by the model, subject only to shared output tokens."""
import statistics
import time
from . import real
from .vp_calibrate import RULE,act,start,G,LIMIT,SAMPLING
from .vp_data import canonical
from .vp_verify import visual_tokens
from .rl_core import encode

OPEN=("You may answer directly or call zoom to inspect a higher-resolution crop of the original image. "
      "After each crop you may answer or call zoom again. All coordinates refer to the original full image. ")

def begin(view,question,mode):
    if mode=="preview":return start(view,question,mode)
    return [{"role":"user","content":[dict(type="image",image=view),
        dict(type="text",text=OPEN+real.BOX+RULE+"\n"+question)]}]

def image_count(h):
    return sum(1 for turn in h if isinstance(turn.get("content"),list)
                 for c in turn["content"] if c.get("type")=="image")

def generate_open(processor,model):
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
        assert batch["image_grid_thw"].shape[0]==sum(image_count(h) for h in histories)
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

def rollout(tasks,images,mode,generate):
    assert mode in ("preview","greedy","box")
    assert len(tasks)==len(images)
    jobs=[]
    for i,(t,(_,view)) in enumerate(zip(tasks,images)):
        for draw in range(G if mode=="box" else 1):
            jobs.append(dict(i=i,history=begin(view,t["question"],mode),calls=[],left=LIMIT,
                turns=[],draw=draw if mode=="box" else None,visual=visual_tokens(*view.size)))
    pending=jobs
    while pending:
        replies=generate([j["history"] for j in pending],mode,[j["left"] for j in pending])
        assert len(replies)==len(pending)
        again=[]
        for j,turn in zip(pending,replies):
            assert turn["visual"]==j["visual"] and 0<turn["generated"]<=j["left"]
            j["turns"].append(turn)
            j["left"]-=turn["generated"]
            reason,pred=act(turn,mode!="preview")
            if reason=="zoom":
                c=real.add_crop(j["history"],images[j["i"]][0],"box",pred)
                if c:
                    c["coverage"]=None
                    j["calls"].append(c)
                    j["visual"]+=visual_tokens(*c["size"])
                    if j["left"]:
                        again.append(j)
                        continue
                reason,pred=("truncated" if c else "invalid_coordinates"),None
            j.update(reason=reason,pred=pred)
        pending=again
    result=[]
    for j in jobs:
        i=j["i"]
        t=tasks[i]
        calls=j["calls"]
        result.append(dict(id=t["sample_id"],group=t["group"],mode=mode,draw=j["draw"],
            pred=j["pred"],reason=j["reason"],turns=j["turns"],preview_size=images[i][1].size,
            correct=canonical(j["pred"],t["group"])==canonical(t["answer"],t["group"]),
            call=calls[0] if calls else None,calls=calls))
    return result

def replay_open(task,pair,r):
    full,view=pair
    assert task["sample_id"]==r["id"] and r["mode"]=="box"
    h=begin(view,task["question"],"box")
    for k,turn in enumerate(r["turns"]):
        if k:
            c=r["calls"][k-1]
            assert act(r["turns"][k-1],True)==("zoom",c["args"])
            actual=real.add_crop(h,full,"box",c["args"])
            assert actual["crop_sha256"]==c["crop_sha256"] and actual["rect"]==c["rect"]
        assert image_count(h)==1+k
        yield h,turn

def assign(rows):
    assert len(rows)%4==0
    for i in range(0,len(rows),4):
        group=rows[i:i+4]
        assert len({r["id"] for r in group})==1 and [r["draw"] for r in group]==list(range(4))
        fee=.1 if any(r["correct"] for r in group) else 0.
        rewards=[]
        for r in group:
            valid=r["reason"]=="answer"
            assert valid or not r["correct"]
            r["reward"]=float(r["correct"])-fee*len(r["calls"]) if valid else -.25
            rewards.append(r["reward"])
        mu,sd=statistics.mean(rewards),statistics.stdev(rewards)
        for r in group:
            r.update(mean=mu,std=sd,adv=(r["reward"]-mu)/(sd+.0001) if sd else 0.,
                     length=sum(t["generated"] for t in r["turns"]))
