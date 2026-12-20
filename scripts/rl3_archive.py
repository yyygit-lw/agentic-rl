"""Only version 3 records and selected checkpoint files, no account or machine information."""
import tarfile,hashlib,json
from pathlib import Path

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
base=Path("runs/rl3")
assert sha(base/"verified/results.csv")==sha(base/"recheck/results.csv")
files=[p for p in base.rglob("*") if p.is_file() and p.suffix not in (".tmp",".part",".pt",".safetensors")]
files.extend(Path("runs")/s for s in ["rl3-train.log","rl3-fresh.log"])
weights=[]
for seed in (70000,170000,270000):
    folder=base/f"F-{seed}"
    state=json.loads((folder/"last.json").read_text())
    assert state["step"]==200
    for n in {200,state["best"]["step"]}:
        if n<=50:continue
        path=folder/f"s{n:03d}"/"adapter_model.safetensors"
        assert sha(path)==json.loads((path.parent/"step.json").read_text())["hash"]
        weights.append(path)
    opt=folder/state["optimizer"]
    assert sha(opt)==state["opt_hash"]
    weights.append(opt)
for label,paths in [("records",files),("models",weights)]:
    dst=Path(f"runs/rl3-{label}.tar")
    assert not dst.exists()
    tmp=dst.with_suffix(".part")
    with tarfile.open(tmp,"w") as archive:
        for p in sorted(paths):archive.add(p,recursive=False)
    tmp.replace(dst)
    print("PACK",dst,dst.stat().st_size,sha(dst),flush=True)
