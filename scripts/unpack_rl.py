"""Unpack the private backup after transfer. Do not overwrite unrelated files."""
import sys,tarfile,hashlib,shutil,os
from pathlib import Path

def digest(src):
    with src.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def unpack(src,expected):
    assert digest(src)==expected
    os.umask(0o077)
    count=0
    with tarfile.open(src,"r:") as f:
        for item in f:
            if item.isdir():continue
            p=Path(item.name)
            assert item.isfile() and not p.is_absolute() and ".." not in p.parts
            assert p.parts[:2]==("runs","rl1") or (len(p.parts)==2 and p.parts[0]=="runs" and p.suffix in (".txt",".log")) or p==Path("data/public-cache/vp1/ood-v1.jsonl")
            assert p.resolve().is_relative_to(Path.cwd()) and not p.is_symlink()
            p.parent.mkdir(exist_ok=True,parents=True)
            with f.extractfile(item) as stream:
                if p.exists():
                    assert digest(p)==hashlib.file_digest(stream,"sha256").hexdigest(),p
                else:
                    tmp=p.with_suffix(p.suffix+".unpack")
                    with tmp.open("xb") as fp:
                        shutil.copyfileobj(stream,fp)
                    tmp.replace(p)
            count+=1
    print(src,"verified",count)

if __name__=="__main__":
    unpack(Path(sys.argv[1]),sys.argv[2])
