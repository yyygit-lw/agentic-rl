"""Compare the earlier batched baseline against the batch-one paired benchmark."""
from collections import Counter
from .rl_eval import get,file_for,read,BASE
from .rl_core import replace
from .vp_full import OUT
from .rl_metrics import csvout,paired
from .vp_data import ROOT
from pathlib import Path

def compare():
    result={}
    old=read(OUT/"test"/"predictions.jsonl")
    table=[]
    for before,after in [("greedy","free"),("preview","preview")]:
        d={r["id"]:r for r in old if r["mode"]==before}
        new=get(file_for("base","test",after))["rows"]
        assert len(d)==len(new)==300
        a=[d[r["id"]] for r in new]
        for x,y in zip(a,new):
            assert list(x["preview_size"])==list(y["preview_size"])
            assert [x["turns"][0][k] for k in ("visual","input_tokens")]==[y["turns"][0][k] for k in ("visual","input_tokens")]
            table.append(dict(id=x["id"],condition=after,old_ok=x["correct"],new_ok=y["correct"],
                       old_call=bool(x["call"]),new_call=bool(y["call"]),old_pred=x["pred"],new_pred=y["pred"],
                       same_tokens=[t["token_ids"] for t in x["turns"]]==[t["token_ids"] for t in y["turns"]]))
        result[after]=dict(paired=paired([r["correct"] for r in new],[r["correct"] for r in a]),
              old=sum(r["correct"] for r in a),new=sum(r["correct"] for r in new),
              changed_calls=sum(bool(x["call"])!=bool(y["call"]) for x,y in zip(a,new)),
              changed_tokens=sum(not r["same_tokens"] for r in table if r["condition"]==after))
    csvout(Path("reports/baseline-drift.csv"),table)
    replace(Path("reports/baseline-drift.json"),result)
    print(result)

if __name__=="__main__":compare()
