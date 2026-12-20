"""Independent reload, causal image-input sanity test and export of policy traces."""
import json,copy,argparse
from pathlib import Path
from .vp_full import real,prepare,read,ROOT,start,sha,LIMIT
from .rl_core import generator,encode,replace,fingerprint,build,replay
from .rl_eval import single,BASE,DEST,file_for,open_model,get
from .rl_metrics import cases,collect

def export():
    groups,data=collect()
    picks=cases(groups)
    train=[r for r in read(ROOT/"train.jsonl")]
    bank={t["sample_id"]:t for t in train+data["test"]}
    saved=get(BASE/"B"/"last.json")["checks"]
    b=get(BASE/"B"/f'batch-{saved["step"]:03}.json')
    example=[r for r in b["rows"] if r["id"]==saved["id"]]
    assert len(example)==4
    selected={v[0] for v in picks.values() if v}
    trial=next((r for r in groups["test","B.free"] if r["call"] and r["reason"]=="answer"),groups["test","B.free"][0])
    selected.add(trial["id"])
    selected.add(saved["id"])
    entries={}
    for i in sorted(selected):
        t=bank[i]
        full,view=prepare(t)
        images=BASE/"views"
        images.mkdir(exist_ok=True)
        folder=images/i
        folder.mkdir(exist_ok=True)
        view.save(folder/"preview.png")
        if i==saved["id"]:
            real.resize(full,1344).save(folder/"overview.jpg",quality=94)
            rows=[("train."+str(r["draw"]),r) for r in example]
        else:
            rows=[(mode,r) for (split,mode),recs in groups.items() if split=="test" and mode!="B.high" for r in recs if r["id"]==i]
        for mode,r in rows:
            if r["call"]:
                crop=real.rgb(full,r["call"]["rect"])
                assert real.digest(crop.tobytes())==r["call"]["crop_sha256"]
                crop.save(folder/(mode+".png"))
        entries[i]=dict(task=t,rows=dict(rows))
        full.close()
        view.close()
    replace(BASE/"gallery.json",dict(cases=picks,train=saved["id"],step=saved["step"],trial=trial["id"],entries=entries))
    print("gallery",len(selected),{k:len(v) for k,v in picks.items()},"training",saved["id"],"repeat",trial["id"])

def reproduce(arm):
    import torch
    from .rl_train import tensor_sha
    gallery=get(BASE/"gallery.json")
    assert fingerprint(BASE/arm/"s200"/"adapter_model.safetensors")==get(DEST/"freeze.json")["spec"]["runs"][arm]["weights"]
    p,m=open_model(arm)
    gen=generator(p,m)
    ex=gallery["entries"][gallery["trial"]]
    t=ex["task"]
    r=single(t,prepare(t),"free",p,m,gen)
    expected=ex["rows"][arm+".free"]
    for k in ("pred","reason","correct","turns"):
        assert r[k]==expected[k],k
    assert (r["call"] or {}).get("crop_sha256")== (expected["call"] or {}).get("crop_sha256")
    print("verified clean reload",arm,r["id"],r["pred"],bool(r["call"]))
    result=dict(arm=arm,at=real.now(),trial=r["id"],matched=True,turns=r["turns"])
    if arm=="B":
        train=gallery["entries"][gallery["train"]]
        t=train["task"]
        row=next(r for r in train["rows"].values() if "audit_prompt_ids" in r["turns"][0])
        pair=prepare(t)
        audit=[]
        for h,turn in replay(t,pair,row):
            b=encode(p,[h],"box")
            assert b["input_ids"][0].tolist()==turn["audit_prompt_ids"]
            assert tensor_sha(b["pixel_values"])==turn["audit_pixels"]
            assert int((b["input_ids"]==m.config.image_token_id).sum())==turn["visual"]
            audit.append(dict(grid=b["image_grid_thw"].tolist(),input_ids=turn["audit_prompt_ids"],
                         reply=turn["token_ids"],mask=[0]*turn["input_tokens"]+[1]*turn["generated"],
                         pixels=turn["audit_pixels"]))
        assert len(audit)==2
        result["audit"]=audit
        full,view=pair
        tile=h[-1]["content"][0]["image"]
        rect=row["call"]["rect"]
        # Same size and same text/action IDs, second picture only is swapped.
        w,H=full.size
        x,y=(rect[0]+rect[2])/(2*w),(rect[1]+rect[3])/(2*H)
        other=full.crop((0 if x>.5 else 3*w//4,0 if y>.5 else 3*H//4,
                         w//4 if x>.5 else w,H//4 if y>.5 else H)).resize(tile.size)
        other.save(BASE/"views"/t["sample_id"]/"swapped.png")
        def inspect(image):
            h[-1]["content"][0]["image"]=image
            b=encode(p,[h],"box")
            cut=int(b["image_grid_thw"][0].prod())
            hashes=dict(ids=tensor_sha(b["input_ids"]),preview=tensor_sha(b["pixel_values"][:cut]),
                        crop=tensor_sha(b["pixel_values"][cut:]),image=sha(image.tobytes()))
            with torch.inference_mode():
                logits=m(**b.to("cuda"),use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
            return hashes,logits.softmax(-1),gen([h],"greedy",[LIMIT])[0]["text"]
        orig,u,a=inspect(tile)
        alt,v,b=inspect(other)
        assert orig["ids"]==alt["ids"] and orig["preview"]==alt["preview"] and orig["crop"]!=alt["crop"]
        tv=float((u-v).abs().sum()/2)
        assert tv>0 and orig["image"]==row["call"]["crop_sha256"]
        result["swap"]=dict(original=orig,alternate=alt,first_token_TV=tv,outputs=[a,b],id=t["sample_id"])
        print("swap",tv,a,b)
    replace(BASE/f"proof-{arm}.json",result)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reload",choices=["A","B"])
    arm=p.parse_args().reload
    reproduce(arm) if arm else export()
