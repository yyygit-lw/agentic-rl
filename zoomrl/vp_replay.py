"""Export the exact preview and tool images for private calibration review."""
import json
from pathlib import Path
from .vp_analyze import OUT,RUNS,load,starter,reward
from .vp_calibrate import load_image,calibration,read,real


def main():
    tasks=calibration()
    (OUT/"views").mkdir(parents=True,exist_ok=True)
    tables={k:load(k,tasks)[0] for k in RUNS}
    demo={g["n"] for g in starter(tables[384])}
    runs={k:iter(read(path/"predictions.jsonl")) for k,path in RUNS.items()}
    payload={k:[] for k in RUNS}
    for n,t in enumerate(tasks,1):
        with load_image(t) as full:
            for side,stream in runs.items():
                base=OUT/"views"/f"{side}-{n}"
                real.resize(full,side).save(str(base)+"-preview.png",compress_level=1)
                ctl=dict(preview=next(stream))
                draws=[next(stream) for _ in range(4)]
                if t["bbox"]:
                    ctl["box_ref"]=next(stream)
                for k,r in [(j+1,d) for j,d in enumerate(draws)]+[("ref",ctl.get("box_ref"))]:
                    if not r:
                        continue
                    assert r["id"]==t["sample_id"]
                    if r["mode"]=="box":
                        r.update(A=reward(r,"A"),B=reward(r))
                    if r["call"]:
                        tile=real.rgb(full,r["call"]["rect"])
                        assert real.digest(tile.tobytes())==r["call"]["crop_sha256"]
                        tile.save(str(base)+f"-{k}.png",compress_level=1)
                payload[side].append(dict(n=n,stats=tables[side][n-1],side=side,starter=n in demo,
                                          task=t,draws=draws,controls=ctl))
    template=Path("demo/vp1.html.in").read_text()
    assert template.count("/*DATA*/[]")==1
    data=json.dumps(payload,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"replay.html").write_text(template.replace("/*DATA*/[]",data))
    print("Generated",sum(map(len,payload.values())),"groups")


if __name__=="__main__":
    main()
