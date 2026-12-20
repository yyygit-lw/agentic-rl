"""Restore V1 image, table and annotation files and replay all published V1 traces."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
import argparse
import json

from .sft_audit import check_source
from .sft_build import BASE, FILES, SPLITS
from .sft_fetch import ARCH, check
from .sft_io import ROOT, file_sha, read, sha


def restore_sources():
    (ROOT / "sources").mkdir(exist_ok=True)
    with ZipFile(ARCH) as archive:
        for item in read(ROOT / "sources.jsonl"):
            name = item["source"]
            for ext, directory in FILES.items():
                filename = f"{name}.{ext}"
                data = archive.read(f"{BASE}train/{directory}/{filename}")
                expected = item["sha256" if ext == "png" else ext + "_sha"]
                path = ROOT / "sources" / filename
                if sha(data) != expected or (path.exists() and file_sha(path) != expected):
                    raise ValueError(f"Inconsistent file: {filename}")
                if not path.exists():
                    path.write_bytes(data)
            yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or not __debug__:
        parser.error("Run without -O and use a positive worker count.")
    check(ARCH)
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    for key, expected in manifest["sha256"].items():
        if file_sha(ROOT / f"{key}.jsonl") != expected:
            raise ValueError(f"Modified V1 dataset: {key}")
    rows = {r["id"]: r for split in SPLITS for r in read(ROOT / f"{split}.jsonl")}
    groups = defaultdict(list)
    for task in read(ROOT / "evidence.jsonl"):
        groups[task["source"]].append((task, rows[task["id"]]))
    jobs = ((ROOT, item, groups[item["source"]], True) for item in restore_sources())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        n = sum(pool.map(check_source, jobs, chunksize=12))
    if n != len(rows) or n != manifest["overall"]["episodes"]:
        raise ValueError("Incorrect number of replayed V1 episodes")
    print(f"Verified {n} V1 episodes across {len(groups)} charts")


if __name__ == "__main__":
    main()
