"""Replay two recorded first zoom actions on the CPU, without model weights."""
import argparse

from .loc_reward import bonus, measure
from .real import rectangle

# Validation case mix_two_col_62552_0, using label geometry only.
GEO = {
    "target": [311, 447, 336, 459],
    "axis": 0,
    "centers": [132.5, 170.5, 208.5, 247.5, 285.5, 323.5, 362, 400.5,
                438.5, 476.5, 514.5, 553.5, 591.5, 629.5, 667.5, 706.5],
    "index": 5,
    "spacing": 38.0,
    "size": [800, 557],
}
ACTIONS = {"SFT": ([251, 707, 509, 920], "2009"), "DPO": ([280, 707, 538, 920], "2010")}


def score(coords):
    rect = rectangle("box", {"bbox_2d": coords}, *GEO["size"])
    if rect is None:
        raise ValueError("Expected 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000")
    row = {"calls": [{"rect": rect}], "reason": "answer"}
    return dict(measure(GEO, row), rect=rect, coverage_bonus=bonus("B", GEO, row),
                center_bonus=bonus("C", GEO, row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    args = parser.parse_args()
    rows = ACTIONS if args.box is None else {"custom": (args.box, "n/a")}
    print("Target year 2010 | B and C are offline localization bonuses only")
    for name, (coords, answer) in rows.items():
        try:
            info = score(coords)
        except ValueError as e:
            parser.error(str(e))
        print(f"{name:6}  rect={info['rect']}  coverage={info['coverage']:.0%}  "
              f"offset={info['offset']:.1f}px  hit={info['hit']}  "
              f"B={info['coverage_bonus']:.3f}  C={info['center_bonus']:.3f}  answer={answer}")


if __name__ == "__main__":
    main()
