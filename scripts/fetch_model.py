"""Fetch one pinned checkpoint for offline training. Python 3 + requests only."""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REPO = "Qwen/Qwen3-VL-4B-Instruct"
REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
HF = f"https://huggingface.co/{REPO}/resolve/{REV}/"
MS = f"https://modelscope.cn/models/{REPO}/resolve/master/"
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "models/Qwen3-VL-4B-Instruct")
DEST.mkdir(parents=True, exist_ok=True)
META = DEST.parent / f"{DEST.name}.{REV}.json"
if not META.exists():
    r = requests.get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true", timeout=30)
    r.raise_for_status()
    meta = r.json()
    assert meta["sha"] == REV and meta["id"] == REPO
    META.write_text(json.dumps(dict(repo=REPO, revision=REV, files=meta["siblings"]), indent=2))
manifest = json.loads(META.read_text())
assert manifest["revision"] == REV and manifest["repo"] == REPO
files = manifest["files"]


def verify(path, info):
    if path.stat().st_size != info["size"]:
        return False
    if "lfs" in info:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == info["lfs"]["sha256"]
    prefix = f"blob {info['size']}\0".encode()
    return hashlib.sha1(prefix + path.read_bytes()).hexdigest() == info["blobId"]


def fetch(info):
    name, size = info["rfilename"], info["size"]
    assert Path(name).name == name and name not in ("", ".", "..")
    out = DEST / name
    if out.exists():
        if not verify(out, info):
            raise ValueError(f"Existing file mismatch: {out}")
        print("Verified", name)
        return
    part = DEST / (name + ".part")
    # Use the regional source for large shards. Accept only exact HF digest matches.
    sources = [MS, HF] if "lfs" in info else [HF, MS]
    for attempt in range(6):
        try:
            start = part.stat().st_size if part.exists() else 0
            url = sources[attempt // 3] + name
            if start < size:
                headers = {"Range": f"bytes={start}-"} if start else {}
                with requests.get(url, stream=True, headers=headers, timeout=(12, 45)) as r:
                    r.raise_for_status()
                    if r.status_code == 200:
                        start = 0
                    elif not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Invalid range")
                    print("Downloading", name, url.split("/")[2], start, size)
                    with part.open("ab" if start else "wb") as f:
                        for chunk in r.iter_content(1024 * 1024):
                            f.write(chunk)
            if part.stat().st_size < size:
                raise IOError("Incomplete file")
            if not verify(part, info):
                part.rename(DEST / f"{name}.bad-{time.time_ns()}")
                raise ValueError("Checksum mismatch")
            part.rename(out)
            print("Verified", name)
            return
        except (OSError, ValueError, requests.RequestException) as exc:
            print("Retry", name, type(exc).__name__)
            time.sleep(2)
    raise RuntimeError(f"Could not verify {name}")


with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, sorted(files, key=lambda f: -f["size"])))
print("Verified snapshot", REPO, REV, len(files), sum(f["size"] for f in files), "bytes")
