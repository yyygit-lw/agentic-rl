"""Inspect this Qwen3-VL snapshot offline after fetch_model.py checks the hashes.
Only the JSON index and the two safetensors headers are read. No model imports.
"""
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "models/Qwen3-VL-4B-Instruct")
index = json.loads((root / "model.safetensors.index.json").read_text())
config = json.loads((root / "config.json").read_text())
if config["model_type"] != "qwen3_vl":
    raise ValueError("Unexpected architecture")
weight_map = index["weight_map"]
seen = {}
total = 0
elements = 0
dtypes = set()
shards = sorted(set(weight_map.values()))
for shard in shards:
    if Path(shard).name != shard:
        raise ValueError("Invalid path in index")
    path = root / shard
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 100_000_000:
            raise ValueError(f"{shard}: unexpected header length")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    offset = 0
    for name, tensor in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        if name in seen or weight_map.get(name) != shard:
            raise ValueError(f"Index mismatch: {name}")
        seen[name] = shard
        begin, end = tensor["data_offsets"]
        count = math.prod(tensor["shape"])
        dtype = tensor["dtype"]
        if begin != offset or end - begin != count * {"BF16": 2, "F32": 4, "F16": 2}[dtype]:
            raise ValueError(f"Invalid tensor offsets: {name}")
        offset = end
        elements += count
        dtypes.add(dtype)
    if offset + n + 8 != path.stat().st_size:
        raise ValueError(f"Size mismatch: {shard}")
    total += offset

if seen != weight_map or total != index["metadata"]["total_size"]:
    raise ValueError("Incomplete weight map or total size mismatch")
print(json.dumps(dict(architecture=config["architectures"], shards=shards,
                      tensors=len(seen), elements=elements, dtypes=sorted(dtypes),
                      tensor_bytes=total, index_matches=True), indent=2))
