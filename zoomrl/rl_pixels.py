"""Post-hoc sensitivity only. With no free calls, the matched size equals preview."""
import argparse,time
from .rl_eval import DEST,BASE,get,real,prepare,open_model,generator,data,single,file_for,replace,fingerprint
from .rl_metrics import audit,stats,paired

OUT=BASE/"pixels416.json"

def run():
    import torch
    from .vp_calibrate import load_image
    assert get(file_for("B","test","high"))["info"]["side"]==384
    assert fingerprint(BASE/"B"/"s200"/"adapter_model.safetensors")==get(DEST/"freeze.json")["spec"]["runs"]["B"]["weights"]
    p,m=open_model("B")
    gen=generator(p,m)
    sets=data()
    for t in sets["validation"][:3]:
        single(t,prepare(t),"high",p,m,gen)
    begin=real.now()
    rows=[]
    for t in sets["test"]:
        full=load_image(t)
        torch.cuda.synchronize()
        tic=time.perf_counter()
        r=single(t,(full,real.resize(full,416)),"high",p,m,gen)
        torch.cuda.synchronize()
        r.update(ms=(time.perf_counter()-tic)*1000,model="B",split="test")
        full.close()
        rows.append(r)
        if len(rows)%100==0:print(len(rows),real.now())
    replace(OUT,dict(rows=rows,begin=begin,end=real.now(),side=416))

def analyze():
    rows=get(OUT)["rows"]
    free=get(file_for("B","test","free"))["rows"]
    assert len(rows)==300
    for t,r in zip(data()["test"],rows):
        audit(t,r)
        assert max(r["preview_size"])==416
    obj=dict(**stats(rows),vs_free=paired([r["correct"] for r in rows],[r["correct"] for r in free]))
    replace(BASE/"pixels416-summary.json",obj)
    print(obj)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--report-only",action="store_true")
    if not p.parse_args().report_only:run()
    analyze()
