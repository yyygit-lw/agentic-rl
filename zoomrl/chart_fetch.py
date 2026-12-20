"""Pinned ChartQA files. Keep data in the ignored project cache."""
from pathlib import Path
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("data/public-cache/chart1")
REV = "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5"
FILES = {
    "train-00000-of-00003-49492f364babfa44.parquet": (219024215,"169979f8a8c64ba93ac1be22916bf9b49c9c2e4c57f5c0104e6f671f2aacd83a"),
    "val-00000-of-00001-0f11003c77497969.parquet": (50225558,"de58d649aaac8343e6a3fa5ab362a0458d5b5374f4112a95fea5d1d9253dd86e"),
    "test-00000-of-00001-e2cd0b7a0f9eb20d.parquet": (68898419,"efcf31333368c485eb569ec7bd4cc3694bd0e8e1a06c503124b51d27c924491d"),
    "train-00001-of-00003-7302bae5e425bbc7.parquet": (310674206,"a8819291729c807f163b93dcb2dc1fe60044d56412a0c0626cb7312df7392140"),
    "train-00002-of-00003-194c9400785577a2.parquet": (315273201,"528133aec54c7e948f40b8af56b083b98f9b7d1fdcdd1cd9e375f3df984f7ae4"),
}

def check(path,name):
    size,digest=FILES[name]
    if path.stat().st_size!=size:raise ValueError("wrong byte count")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:raise ValueError("bad checksum")

def fetch(name):
    import requests
    f=ROOT/name
    if f.exists():
        check(f,name)
        return
    part=f.with_suffix(".part")
    for host in ("huggingface.co","hf-mirror.com","huggingface.co"):
        url=f"https://{host}/datasets/HuggingFaceM4/ChartQA/resolve/{REV}/data/{name}"
        try:
            with requests.get(url,stream=True,timeout=(15,65)) as r:
                if r.status_code!=200:raise ValueError(r.status_code)
                with part.open("wb") as out:
                    for chunk in r.iter_content(1048576):
                        out.write(chunk)
                        if out.tell()>FILES[name][0]:raise ValueError("overrun")
            check(part,name)
            part.replace(f)
            print("OK",name,flush=True)
            return
        except (OSError,ValueError) as e:
            print(name,host,type(e).__name__,str(e)[:12],flush=True)
            time.sleep(2)
    raise RuntimeError(name)

if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,FILES))
    print("VERIFIED",REV)
