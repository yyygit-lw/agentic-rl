"""Check recorded token streams and regenerate three batches with gold fields removed."""
from .sft_validate import audit_train,OUT,load,real,replace,generate_open,build
from .sft_baseline import BATCH
from .sft_io import ROOT,read
from .chart_open import rollout
from PIL import Image

def main():
    import torch
    last,_=audit_train()
    p,m=build(OUT/last["adapter"])
    gen=generate_open(p,m)
    eos=m.generation_config.eos_token_id
    eos=eos if isinstance(eos,list) else [eos]
    total=0
    for mode in ("preview","greedy"):
        rows=load(OUT/"eval"/(mode+".json"))["rows"]
        for r in rows:
            for t in r["turns"]:
                ids=t["token_ids"]
                assert not t.get("scripted") and (ids[-1] in eos)==t["eos"]
                assert p.tokenizer.decode(ids[:-1] if t["eos"] else ids,skip_special_tokens=False)==t["text"]
                total+=1
    # Only retain a filename and the first user question for each run. No reference actions.
    prompts=[(r["id"].rsplit("_",1)[0],r["messages"][0]["content"][1]["text"].rsplit("\n",1)[-1])
             for r in read(ROOT/"dev.jsonl")]
    matches=[]
    starts=[0,12,len(prompts)-BATCH]
    for i in starts:
        items=[];images=[]
        for j,(source,question) in enumerate(prompts[i:i+BATCH]):
            with Image.open(ROOT/"sources"/(source+".png")) as im:full=im.convert("RGB")
            images.append((full,real.resize(full,384)))
            # The rollout scorer requires a string. This constant is intentionally impossible.
            items.append(dict(sample_id=str(j),question=question,group="digits",answer="__withheld__"))
        torch.manual_seed(402000+i)
        generated=rollout(items,images,"greedy",gen)
        for j,r in enumerate(generated):
            expect=rows[i+j]
            matches.append([t["token_ids"] for t in r["turns"]]==[t["token_ids"] for t in expect["turns"]]
                           and [c["crop_sha256"] for c in r["calls"]]==[c["crop_sha256"] for c in expect["calls"]])
        for pair in images:
            for im in pair:im.close()
    summary=dict(adapter=last["hash"],batch_starts=starts,token_streams=total,
                 blind_total=len(matches),blind_exact=sum(matches),at=real.now())
    replace(OUT/"blind.json",summary)
    print("BLIND",summary,flush=True)
    assert all(matches)

if __name__=="__main__":main()
