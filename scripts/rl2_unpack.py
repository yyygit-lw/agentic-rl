"""Verify the private SSH transfer and extract under the experiment tree, with no overwrites."""
import hashlib,tarfile,sys,shutil,os
from pathlib import Path

def check(f):
    return hashlib.file_digest(f,"sha256").hexdigest()

def go(archive,expected):
    with archive.open("rb") as f:assert check(f)==expected
    os.umask(0o077)
    n=0
    with tarfile.open(archive,mode="r:") as tar:
        for item in tar:
            p=Path(item.name)
            assert item.isfile() and ".." not in p.parts and not p.is_absolute()
            assert p.parts[:2]==("runs","rl2") or str(p) in {
                "runs/rl2-train-v1.log","runs/rl1/A/s050/adapter_model.safetensors","runs/rl1/B/s050/adapter_model.safetensors"}
            assert p.resolve().is_relative_to(Path.cwd()) and not p.is_symlink()
            p.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(item) as src:
                if p.exists():
                    with p.open("rb") as local:assert check(src)==check(local),p
                else:
                    temp=p.with_suffix(p.suffix+".unpack")
                    with temp.open("xb") as output:shutil.copyfileobj(src,output)
                    temp.replace(p)
            n+=1
    print(n,"verified",archive)

if __name__=="__main__":go(Path(sys.argv[1]),sys.argv[2])
