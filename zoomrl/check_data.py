"""Check the published annotations and pilot images offline, without a model or ZIP."""
import json
from pathlib import Path

from .build import audit
from .dpo_train import DATA, PAIRS_SHA, samples
from .loc_data import dataset
from .mix_train import ROOT, inputs
from .sft_io import ROOT as V1, file_sha, read


def verify(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f"Digest mismatch: {path}")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable research protocol checks")
    pilot = Path("data/pilot-v1")
    info = json.loads((pilot / "manifest.json").read_bytes())
    verify(pilot / "tasks.jsonl", info["tasks_sha256"])
    verify(Path("data/fonts") / info["font"], info["font_sha256"])
    summary = audit(pilot)
    if summary != info["audit"]:
        raise ValueError("Pilot summary mismatch")
    print(f"Pilot: {summary['all']['count']} tasks with originals and previews")

    v1 = json.loads((V1 / "manifest.json").read_bytes())
    for name, digest in v1["sha256"].items():
        verify(V1 / f"{name}.jsonl", digest)
    print(f"V1: {v1['overall']['episodes']} traces")

    v2 = inputs()
    verify(ROOT / "index.jsonl", v2["index"])
    for name, digest in v2["files"].items():
        path = ROOT / f"{name}.jsonl"
        if name in {"private/test", "private/native_test"} and not path.exists():
            continue
        verify(path, digest)
    split = {}
    for item in read(ROOT / "sources.jsonl"):
        if split.setdefault(item["sha256"], item["split"]) != item["split"]:
            raise ValueError(f"Image repeated across splits: {item['source']}")
    print(f"V2: {v2['mixed']['train']['rows']} SFT traces, {v2['native']['train']['rows']} RL prompts")

    verify(DATA / "manifest.json", PAIRS_SHA)
    meta = json.loads((DATA / "manifest.json").read_bytes())
    verify(DATA / "pairs.json", meta["sha"])
    verify(Path("zoomrl/dpo_data.py"), meta["code"])
    print(f"Localization: {len(dataset())} tasks, {len(samples())} DPO pairs")


if __name__ == "__main__":
    main()
