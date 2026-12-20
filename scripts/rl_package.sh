#!/usr/bin/env bash
set -eu -o pipefail
umask 077
test -s runs/rl1/proof-B.json
test -s runs/rl1/proof-A.json
cmp runs/rl1/summary/results.csv runs/rl1/recheck/results.csv
name=runs/rl1-private-v1.tar
test ! -e "$name"
python - <<'PY'
from zoomrl.rl_gate import BASE,get,verify
from zoomrl.rl_core import fingerprint
from pathlib import Path
paths=[]
for root in (BASE,):
    for p in sorted(root.rglob("*")):
        if p.is_file() and "progress" not in p.parts and p.suffix not in {".part",".pt",".safetensors"}:
            paths.append(p)
for name in ("pilot","A","B"):
    _,s=verify(name)
    arm=BASE/name
    for step in sorted({s["step"],s["best"]["step"]}):
        p=arm/f"s{step:03d}"/"adapter_model.safetensors"
        assert fingerprint(p)==get(p.parent/"step.json")["hash"]
        paths.append(p)
    p=arm/s["optimizer"]
    assert fingerprint(p)==s["opt_hash"]
    paths.append(p)
paths.extend(Path("runs").glob("rl1-*.log"))
paths.extend(Path("data/public-cache/vp1")/f for f in ["ood-v1.jsonl"])
paths.extend([Path("runs/ood-fetch.log")])
Path("runs/rl1-inventory.txt").write_text("".join(f"{p}\n" for p in paths))
print(len(paths),"artifacts")
PY
tar -cf "$name.part" -T runs/rl1-inventory.txt runs/rl1-inventory.txt
mv "$name.part" "$name"
sha256sum "$name" | tee runs/rl1-private-v1.sha256
du -h "$name"
