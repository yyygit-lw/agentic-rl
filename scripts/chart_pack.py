"""Pack only new, validated private files. Run from the project root."""
from pathlib import Path
from hashlib import file_digest
import tarfile,json,sys,os,shutil

D=Path("runs/chart1")
IM=Path("data/public-cache/chart1/images")
ROOT=Path("data/public-cache")
def digest(f):
    with f.open("rb") as src:return file_digest(src,"sha256").hexdigest()

def paths():
    images=[]
    for s in ("train","val","test"):
        for row in (D/(s+".jsonl")).read_text().splitlines():
            t=json.loads(row)
            p=IM/(t["sample_id"]+".img")
            assert digest(p)==t["sha256"]
            images.append(p)
    assert len(set(images))==736
    for arm in ("one","open"):
        meta=json.loads((D/arm/"last.json").read_text())
        assert meta["step"]==50 and digest(D/arm/"s050/adapter_model.safetensors")==meta["hash"]
        assert digest(D/arm/meta["optimizer"])==meta["opt_hash"]
        yield D/arm/"s050/adapter_model.safetensors"
        yield D/arm/meta["optimizer"]
    yield from sorted(images)
    yield from sorted(p for p in D.rglob("*") if p.suffix in {".json",".jsonl"} and p.is_file())
    yield from (Path("runs")/("chart1-"+tag+".log") for tag in ("one","open","one-probe"))

def pack():
    dst=ROOT/"chart1-backup.tar"
    assert not dst.exists()
    tmp=dst.with_suffix(".part")
    with tarfile.open(tmp,"w") as arc:
        for p in paths():arc.add(p,recursive=False)
    tmp.replace(dst)
    print(dst,dst.stat().st_size,digest(dst))

def restore(f,sha):
    if digest(f)!=sha:raise ValueError("digest")
    os.umask(0o077)
    with tarfile.open(f,"r:") as arc:
        for m in arc:
            p=Path(m.name)
            if p.is_absolute() or ".." in p.parts or not m.isfile() or p.is_symlink():raise ValueError(p)
            if not p.resolve().is_relative_to(Path.cwd().resolve()):raise ValueError(p)
            if D not in p.parents and IM!=p.parent and str(p) not in (
                    "runs/chart1-one.log","runs/chart1-open.log","runs/chart1-one-probe.log"):
                raise ValueError(p)
            p.parent.mkdir(exist_ok=True,parents=True)
            with arc.extractfile(m) as inp:
                if p.exists():
                    if digest(p)!=file_digest(inp,"sha256").hexdigest():raise FileExistsError(p)
                else:
                    tmp=Path(str(p)+".unpack")
                    with tmp.open("xb") as o:shutil.copyfileobj(inp,o)
                    tmp.replace(p)
    print("Restored and verified",len(list(paths())),"files")

if __name__=="__main__":
    if len(sys.argv)==1:pack()
    else:restore(Path(sys.argv[1]),sys.argv[2])
