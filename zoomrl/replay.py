"""Manual actions only. Example: python -m zoomrl.replay 2 --zoom 3 1 --answer 225"""
import argparse
import json
from pathlib import Path

from .environment import Episode


def replay(folder, number, zoom=None, answer=None, output=Path("runs/practice")):
    rows = (folder/"tasks.jsonl").read_text().splitlines()
    if not 1 <= number <= len(rows):
        raise ValueError("Use one-based problem numbers")
    record = json.loads(rows[number-1])
    episode = Episode(folder, record)
    print("手动演练 ·", record["question"])
    print("预览", folder/record["preview_ref"])
    if zoom is not None:
        row, col = zoom
        obs = episode.step({"name": "zoom", "arguments": {"row": row, "col": col}})
        if episode.result is None:
            output.mkdir(exist_ok=True, parents=True)
            tile_path = output/f"{record['scene_id']}-r{row}c{col}.png"
            obs["content"][0]["image"].save(tile_path)
            print("高清裁剪", tile_path)
    if episode.result is None and answer is not None:
        episode.step(answer)
    if episode.result is not None:
        result = episode.result
        print(result, "奖励", {g: result.reward(g) for g in "ABC"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--folder", type=Path, default=Path("data/pilot-v1"))
    parser.add_argument("--zoom", type=int, nargs=2)
    parser.add_argument("--answer")
    replay(**vars(parser.parse_args()))
