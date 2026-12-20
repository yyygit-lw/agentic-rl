"""Add selected paired B25 and A cases to the offline gallery without changing scores."""
from .rl_gate import BASE,get
from .rl_core import replace
from .rl_eval import file_for,data,prepare,real

def extend():
    original=get(BASE/"gallery.json")
    entries=original["entries"]
    groups={key:get(file_for(m,"test",mde))["rows"] for key,m,mde in (
        ("A.free","A","free"),("B.free","B","free"),("base.free","base","free"),
        ("B.preview","B","preview"),("B.oracle","B","oracle"),("B.wrong","B","wrong"))}
    for mode in ("free","preview","forced"):
        groups["B25."+mode]=get(BASE/"early"/(mode+".json"))["rows"]
    index={k:{r["id"]:r for r in rows} for k,rows in groups.items()}
    picks={name:[] for name in ["A_success","A_miss","A_hiterror","A_wrong","E_rescue","E_regress","E_miss","E_hiterror"]}
    tasks={t["sample_id"]:t for t in data()["test"]}
    for i in tasks:
        for prefix,mode in (("A","A.free"),("E","B25.free")):
            a=index[mode][i]
            c=a["call"]
            if not c: continue
            if prefix=="A":
                picks["A_success" if a["correct"] else "A_wrong"].append(i)
            else:
                d=index["B25.preview"][i]
                if a["correct"] and not d["correct"]: picks["E_rescue"].append(i)
                if not a["correct"] and d["correct"]: picks["E_regress"].append(i)
            if c["coverage"] is not None:
                if c["coverage"]<.5: picks[prefix+"_miss"].append(i)
                elif not a["correct"]: picks[prefix+"_hiterror"].append(i)
    for i in sorted({ids[0] for ids in picks.values() if ids}):
        t=tasks[i]
        full,view=prepare(t)
        folder=BASE/"extra-views"/i
        folder.mkdir(exist_ok=True,parents=True)
        view.save(folder/"preview.png")
        rows={m:val[i] for m,val in index.items() if i in val}
        for m,r in rows.items():
            if r["call"]:
                tile=real.rgb(full,r["call"]["rect"])
                assert real.digest(tile.tobytes())==r["call"]["crop_sha256"]
                tile.save(folder/(m+".png"))
        entries[i]=dict(task=t,rows=rows,extra=True)
        full.close()
        view.close()
    original["cases"].update(picks)
    replace(BASE/"extra-gallery.json",original)
    print("additional categories",{k:len(v) for k,v in picks.items()})

if __name__=="__main__": extend()
