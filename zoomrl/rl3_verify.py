"""Run the frozen analysis, supplying its missing final log timestamp import."""
import argparse
from pathlib import Path
from . import rl3_stats
from .rl3 import real


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/rl3"))
    args = parser.parse_args()
    # The evaluation lock includes the original rl3_stats.py fingerprint.
    # Only its final print statement refers to real.now(), after all files close.
    rl3_stats.real = real
    rl3_stats.run(args.out)


if __name__ == "__main__":
    main()
