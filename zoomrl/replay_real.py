"""Export verified model inputs for a private, offline review of the 80 pilot problems."""
import json
from .analyze_real import OUTPUT, load_verified, check_record
from .real import MODES, load_image, resize, rgb


def main():
    tasks, outputs = load_verified()
    directory = OUTPUT/"views"
    directory.mkdir(exist_ok=True,parents=True)
    records = []
    for i,t in enumerate(tasks,1):
        img = load_image(t)
        p = outputs[t["sample_id"]]
        for mode in MODES:
            r = p[mode]
            check_record(t,img,mode,r)
            if mode in ("high","preview"):
                view = resize(img,1152 if mode=="high" else 384)
            elif r["call"]:
                view = rgb(img,r["call"]["rect"])
            else:
                continue
            view.save(directory/f"{i}-{mode}.png",compress_level=2)
        records.append(dict(n=i,task=t,results=p))
        del img
    from pathlib import Path
    template = Path("demo/real.html.in").read_text()
    (OUTPUT/"replay.html").write_text(template.replace("/*ROWS*/[]",json.dumps(records).replace("<",r"\u003c")))


if __name__=="__main__":
    main()
