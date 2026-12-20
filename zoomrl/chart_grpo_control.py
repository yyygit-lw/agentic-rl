"""Same pilot questions with greedy decoding. Not used for advantages or fitting."""
from .chart_grpo import BASE,OUT,dataset,build,report,replace,real,file_sha,ADAPTER,load
from .sft_baseline import BATCH,run,generate_open

def main():
    import torch
    items=dataset("pilot")
    p,m=build(BASE)
    gen=generate_open(p,m)
    rows=[]
    for i in range(0,len(items),BATCH):
        torch.manual_seed(402000+i)
        subset=items[i:i+BATCH]
        batch=run(subset,"greedy",gen,p.tokenizer)
        rows.extend(batch)
        print("GREEDY",len(rows),sum(r["correct"] for r in rows),real.now(),flush=True)
    assert len(rows)==len(items)
    path=OUT/"greedy.json"
    record=dict(adapter=ADAPTER,data=file_sha(OUT/"pilot.jsonl"),
                protocol=file_sha(OUT/"pilot/protocol.json"),info=report(rows),rows=rows)
    if path.exists():assert load(path)==record
    else:replace(path,record)
    print("DONE",report(rows),real.now(),flush=True)
if __name__=="__main__":main()
