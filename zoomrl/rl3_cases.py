"""Export paired real examples by prespecified rules, including regressions if present."""
from .rl3 import BASE,SEEDS,get,replace,real
from .rl3_eval import destination,audit,tasks,summary
from .vp_full import prepare
from .rl3_stats import monitor

def export():
    out=BASE/"gallery"
    out.mkdir(exist_ok=True,parents=True)
    selections=[]
    for split,items in [("fresh",audit()),("test",tasks("test"))]:
        for seed in SEEDS:
            cases={step:get(destination(f"F{step}-{seed}",split))["rows"] for step in (50,200)}
            sample={cat:[] for cat in ("recover","regress","late","miss","read_error","direct")}
            for i,t in enumerate(items):
                f=cases[200]["free"][i]
                e=cases[50]["free"][i]
                p=cases[200]["preview"][i]
                c=f["call"]
                if c and f["correct"] and not p["correct"]:sample["recover"].append(i)
                if c and not f["correct"] and p["correct"]:sample["regress"].append(i)
                if not e["correct"] and f["correct"]:sample["late"].append(i)
                if not c and f["correct"]:sample["direct"].append(i)
                if c and c["coverage"] is not None:
                    if c["coverage"]<.5:sample["miss"].append(i)
                    elif not f["correct"]:sample["read_error"].append(i)
            for cat,indices in sample.items():
                if not indices:continue
                i=indices[0]
                t=items[i]
                full,view=prepare(t)
                folder=out/t["sample_id"]
                folder.mkdir(exist_ok=True)
                view.save(folder/"preview.png")
                modes={"early":cases[50]["free"][i],"late":cases[200]["free"][i],
                       "direct":cases[200]["preview"][i],"forced":cases[200]["forced"][i]}
                for k,r in modes.items():
                    assert r["id"]==t["sample_id"]
                    if r["call"]:
                        tile=real.rgb(full,r["call"]["rect"])
                        assert real.digest(tile.tobytes())==r["call"]["crop_sha256"]
                        tile.save(folder/f"{seed}-{k}.png")
                selections.append(dict(split=split,seed=seed,category=cat,n=len(indices),task=t,modes=modes))
                full.close()
                view.close()
    replace(out/"examples.json",selections)
    print("EXAMPLES",len(selections))
if __name__=="__main__":export()
