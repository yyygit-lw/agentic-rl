"""Check real timing & masks before admitting long runs. No new machines or billing APIs."""
from pathlib import Path
import json,statistics as st
from .rl_core import assign,summary,replace,fingerprint
from .vp_data import read,ROOT

BASE=Path("runs/rl1")
def get(p):return json.loads(p.read_text())
def verify(name):
    root=BASE/name
    state=get(root/"last.json")
    cfg=get(root/"config.json")
    assert state["step"]==cfg["steps"] and state["checks"]["action_norm"]>0
    assert cfg["schedule"]==fingerprint(ROOT/"course-v1.jsonl")
    assert fingerprint(root/state["adapter"]/"adapter_model.safetensors")==state["hash"]
    if name=="pilot":
        assert get(root/"resume-5.json")["reloaded"] and len(get(root/"smoke2.json"))==2
    steps=[]
    for g in read(ROOT/"course-v1.jsonl")[:cfg["steps"]]:
        d=get(root/f'batch-{g["step"]:03d}.json')
        rows=d["rows"]
        info=d["info"]
        assert info["step"]==g["step"] and len(rows)==32
        assert [r["id"] for r in rows[::4]]==g["ids"] and len(set(g["ids"]))==8
        old=[(r["adv"],r["reward"]) for r in rows]
        assign(rows,cfg["arm"])
        for r,(a,reward) in zip(rows,old):
            assert abs(a-r["adv"])<1e-6 and reward==r["reward"]
            assert sum(t.get("unmasked",0) for t in r["turns"])==(r["length"] if a else 0)
            if a:
                assert abs(sum(t["surrogate"] for t in r["turns"])+a/32)<1e-6
        assert all(info[k]==v for k,v in summary(rows).items())
        steps.append(info)
    assert state["dev"]["n"]==150
    return steps,state

def gate():
    steps,state=verify("pilot")
    timing=steps[5:]
    secs=[s["step_s"] for s in timing]
    stats=dict(mean=st.mean(secs),p50=st.median(secs),p90=st.quantiles(secs,n=10,method="inclusive")[8],
        peak_mib=max(s["peak_mib"] for s in steps),host_mib=max(s["host_mib"] for s in steps),
        trajectories_per_s=640/sum(secs),active=sum(s["active"] for s in timing),
        updates=sum(s["gradient"]>0 for s in timing),
        **{k:st.mean(s[k] for s in timing) for k in ("io_s","gen_s","tool_env_s","update_s")})
    for k in ("mean","p90"):
        stats[k+"_h_two_arms"]=(400*stats[k]+16*state["dev"]["elapsed"]+120)/3600
    print("preflight",stats,"dev",state["dev"])
    assert stats["peak_mib"]<38000 and stats["updates"]>=15 and stats["p90_h_two_arms"]<5.5
    replace(BASE/"pilot-timing.json",stats)

if __name__=="__main__": gate()
