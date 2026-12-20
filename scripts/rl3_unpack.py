"""Unpack verified experiment output without overwriting pre-existing files."""
from pathlib import Path
import hashlib,sys,os,tarfile,shutil

def checksum(stream):return hashlib.file_digest(stream,"sha256").hexdigest()

def restore(archive,digest):
    with archive.open("rb") as f:
        if checksum(f)!=digest:raise ValueError("archive SHA-256 mismatch")
    os.umask(0o077)
    count=0
    with tarfile.open(archive,"r:") as tar:
        for entry in tar:
            p=Path(entry.name)
            if (not entry.isfile() or p.is_absolute() or ".." in p.parts or p.is_symlink()
                or not p.resolve().is_relative_to(Path.cwd())
                or (p.parts[:2]!=("runs","rl3") and str(p) not in ("runs/rl3-train.log","runs/rl3-fresh.log"))):
                raise ValueError(p)
            p.parent.mkdir(exist_ok=True,parents=True)
            with tar.extractfile(entry) as src:
                if p.exists():
                    with p.open("rb") as dst:
                        if checksum(src)!=checksum(dst):raise FileExistsError(p)
                else:
                    part=p.with_suffix(p.suffix+".unpack")
                    with part.open("xb") as f:shutil.copyfileobj(src,f)
                    part.replace(p)
            count+=1
    print(count,"verified",archive)
if __name__=="__main__":restore(Path(sys.argv[1]),sys.argv[2])
