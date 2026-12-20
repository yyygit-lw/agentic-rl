"""Archive active-step logs, allocations and every s050 adapter. Keep optimizer slots on the GPU host."""
import tarfile,hashlib,json
from pathlib import Path

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
root=Path("runs/rl2")
assert (root/"verified/results.csv").is_file()
assert sha(root/"verified/results.csv")==sha(root/"recheck/results.csv")
paths=[p for p in root.rglob("*") if p.is_file() and p.suffix not in (".pt",".part") and "s025" not in p.parts]
paths+=[Path("runs/rl2-train-v1.log")]
for arm in ["A","B"]:
    paths.extend(Path("runs/rl1",arm,"s050").glob("adapter_model.safetensors"))
checkpoints=[p for p in paths if p.name=="adapter_model.safetensors"]
assert len(checkpoints)==12
for path in checkpoints:
    assert sha(path)==json.loads(path.with_name("step.json").read_text())["hash"]
for kind in ("records","adapters"):
    target=Path("runs",f"rl2-{kind}.tar")
    assert not target.exists()
    with tarfile.open(target.with_suffix(".part"),"w") as tar:
        for p in sorted(paths):
            if (p.suffix==".safetensors")==(kind=="adapters"):tar.add(p,recursive=False)
    target.with_suffix(".part").replace(target)
    print("PACK",target,target.stat().st_size,sha(target),flush=True)
