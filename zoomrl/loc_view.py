"""Generate a self-contained inspection page from the saved greedy validation traces."""
import base64
import json
from io import BytesIO
from pathlib import Path

from .loc_report import ARMS, DEST, LABELS, mp, read_panels


def encode(image):
    b = BytesIO()
    image.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode("ascii")


def make_page(dest, names, entries=None, labels=LABELS):
    if entries is None:
        entries = read_panels(names)["year"]
    cases = []
    for e in entries:
        t, geo = e["q"], e["geo"]
        with mp.views([t]) as (pair,):
            full, preview = pair
            assert list(full.size) == geo["size"]
            im = mp.ROOT/"sources"/(t["source"]+".png")
            case = dict(id=t["sample_id"], question=t["question"], answer=t["answer"],
                        chart=base64.b64encode(im.read_bytes()).decode("ascii"), geo=geo,
                        preview=encode(preview), tiles={}, models={})
            for name in names:
                r = e[name]
                mp.verify(t, r, pair, True, "greedy")
                d = {k:r[k] for k in ("correct","pred","hit","full","area","coverage","offset")}
                d["calls"] = []
                for call in r["calls"]:
                    key = call["crop_sha256"]
                    if key not in case["tiles"]:
                        with mp.real.rgb(full,call["rect"]) as crop:
                            assert mp.real.digest(crop.tobytes()) == key
                            case["tiles"][key] = encode(crop)
                    d["calls"].append(dict(key=key,rect=call["rect"],box=call["args"]["bbox_2d"]))
                case["models"][name] = d
            cases.append(case)
    assert len(cases) == 273 == len({c["id"] for c in cases})
    doc = dict(names={k:labels[k] for k in names}, cases=cases)
    payload = json.dumps(doc, ensure_ascii=False, separators=(",",":")).replace("<", r"\u003c")
    html = Path(__file__).with_name("loc_view.html").read_text(encoding="utf-8")
    assert html.count("__RECORDS__")==1
    dest.write_text(html.replace("__RECORDS__",payload),encoding="utf-8")
    print(dest,len(cases),len(names),"models",round(dest.stat().st_size/1024**2,1),"MiB")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    make_page(DEST/"cases.html",["sft","grpo",*ARMS])
