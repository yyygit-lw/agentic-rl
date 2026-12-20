"""Exploratory cost-aware prompt. Same pilot, unchanged generation and grading."""
from pathlib import Path
import json
import os
from unittest.mock import patch

from . import pilot, environment

EXTRA = "答对得1分，答错得0分，每次放大扣0.1分。看得清时请直接作答，只有看不清时才放大。"


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    out = Path("runs/base-cost-probe")
    rules = environment.RULES + EXTRA
    with patch.object(environment, "RULES", rules), patch.object(pilot, "MODES", ("free",)):
        pilot.evaluate(Path("data/pilot-v1"), out)
    info = dict(prompt=rules, sha256=pilot.digest(Path(__file__).read_bytes()))
    (out/"probe.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
