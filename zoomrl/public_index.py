"""Reconstruct the locked V2 image index from ChartQA, without older runs."""
import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .mix_build import INDEX
from .mix_index import ARCH, ROOT, TR, assign, check, decode, file_sha, identity, native
from .vp_data import save

SPLIT = Path("splits/chart_mix_v2.tsv")
SPLIT_SHA = "6e84b9adcefca0189259a15412ffd124b92c99de36fea94f36df568d5ca2a601"


def selection():
    if file_sha(SPLIT) != SPLIT_SHA:
        raise ValueError("Unexpected split file")
    with SPLIT.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp, delimiter="\t"))
    names = {r["source"] for r in rows}
    if len(names) != len(rows) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        raise ValueError("Invalid or duplicate source ID")
    return rows


def _open_archive():
    global archive
    archive = ZipFile(ARCH)


def _describe(source):
    data = archive.read(TR + "png/" + source + ".png")
    with decode(data) as image:
        return identity(data, image)


def rebuild(workers):
    selected = selection()
    check(ARCH)
    with ZipFile(ARCH) as z:
        questions = native(z)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_open_archive) as pool:
        digests = pool.map(_describe, (s["source"] for s in selected), chunksize=24)
        for item, desc in zip(selected, digests, strict=True):
            name = item["source"]
            family = ("multi" if name.startswith("multi_col_") else
                      "single" if name.startswith("two_col_") else "other")
            rows.append(dict(source=name, prior=item["prior"] == "1", family=family,
                             native=bool(questions.get(name)), **desc))
            if len(rows) % 4000 == 0:
                print("Indexed", len(rows), flush=True)
    assign(rows)
    if any(r["split"] != s["split"] for r, s in zip(rows, selected, strict=True)):
        raise ValueError("Reconstructed split does not match the published assignment")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Rebuild and verify without installing")
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("Use Python without -O and a positive worker count")
    rows = rebuild(args.workers)
    with TemporaryDirectory() as scratch:
        digest = save(Path(scratch) / "index.jsonl", rows)
    if digest != INDEX:
        raise ValueError(f"Unexpected index digest {digest}. Check Pillow and the archive.")
    if not args.check:
        ROOT.mkdir(parents=True, exist_ok=True)
        save(ROOT / "index.jsonl", rows)  # save refuses to overwrite a different index.
    print("Verified", len(rows), "images", digest)


if __name__ == "__main__":
    main()
