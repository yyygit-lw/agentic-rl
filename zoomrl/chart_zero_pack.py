"""Store private zero-cost run records and final restart artifacts, without other runs."""
import sys,os,shutil,tarfile,hashlib
from pathlib import Path
from .chart_zero import ROOT,load,fingerprint

ARCHIVE=Path("data/public-cache/chart-zero.tar")
LOG=Path("runs/chart_zero.log")

def records():
    last=load(ROOT/"last.json")
    assert last["step"]==50 and last==load(ROOT/"s050/step.json")
    model=ROOT/"s050/adapter_model.safetensors"
    opt=ROOT/last["optimizer"]
    assert fingerprint(model)==last["hash"] and fingerprint(opt)==last["opt_hash"]
    assert len(list(ROOT.glob("batch-*.json")))==50
    assert len(list((ROOT/"eval").glob("*.json")))==3
    return [*sorted(ROOT.rglob("*.json")),model,opt,LOG]

def pack():
    dest=ARCHIVE
    assert not dest.exists()
    tmp=dest.with_suffix(".part")
    with tarfile.open(tmp,"w") as arc:
        for p in records():arc.add(p,recursive=False)
    tmp.replace(dest)
    print("PACK",dest,dest.stat().st_size,fingerprint(dest))

def recover(sha):
    if fingerprint(ARCHIVE)!=sha:raise ValueError("Digest mismatch")
    os.umask(0o077)
    names=[]
    with tarfile.open(ARCHIVE,"r:") as arc:
        for m in arc:
            p=Path(m.name)
            if (p.is_absolute() or ".." in p.parts or not m.isfile() or p.is_symlink()
                or not p.resolve().is_relative_to(Path.cwd().resolve())
                or (ROOT not in p.parents and p!=LOG)):raise ValueError(p)
            names.append(p)
            p.parent.mkdir(exist_ok=True,parents=True)
            with arc.extractfile(m) as inp:
                if p.exists():
                    if fingerprint(p)!=hashlib.file_digest(inp,"sha256").hexdigest():raise FileExistsError(p)
                else:
                    tmp=Path(str(p)+".unpack")
                    with tmp.open("xb") as target:shutil.copyfileobj(inp,target)
                    tmp.replace(p)
    assert sorted(names)==sorted(records())
    print(len(names),"verified")
if __name__=="__main__":
    if len(sys.argv)==1:pack()
    else:recover(sys.argv[1])
