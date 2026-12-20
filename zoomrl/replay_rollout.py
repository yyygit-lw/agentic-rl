"""Render a private offline replay using verified crops. No calls to a model or network."""
import json
from pathlib import Path

from . import real, rollout as ro
from .analyze_rollout import REPORT, verify, write_report


def main():
    groups, perf = verify(ro.RUN)
    write_report(groups,perf,REPORT)
    views = REPORT/"views"
    views.mkdir(exist_ok=True)
    for g in groups:
        n,t = g["n"],g["task"]
        with ro.load_image(t) as full:
            real.resize(full,384).save(views/f"{n}-preview.png",compress_level=2)
            for key,r in [("ref",g["controls"]["box_ref"]),*enumerate(g["draws"],1)]:
                if r["call"]:
                    tile = real.rgb(full,r["call"]["rect"])
                    assert real.digest(tile.tobytes())==r["call"]["crop_sha256"]
                    tile.save(views/f"{n}-{key}.png",compress_level=2)
    payload = json.dumps(groups,separators=(",",":")).replace("<",r"\u003c")
    template = Path("demo/rollout.html.in").read_text()
    assert template.count("/*DATA*/[]")==1
    (REPORT/"replay.html").write_text(template.replace("/*DATA*/[]",payload))


if __name__=="__main__":
    main()
