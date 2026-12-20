#!/usr/bin/env bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
if [ "$#" -ge 2 ]; then
    while kill -0 "$2" 2>/dev/null; do sleep 10; done
fi
test -s runs/rl3/fresh.jsonl
python -u -m zoomrl.rl3_eval --seal
if [ "$#" -ge 1 ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 15; done
fi
test -s runs/rl3/F-270000/s200/step.json
python -u -m zoomrl.rl3_eval
python -u -m zoomrl.rl3_verify --out runs/rl3/verified
python -u -m zoomrl.rl3_verify --out runs/rl3/recheck
cmp runs/rl3/verified/results.csv runs/rl3/recheck/results.csv
python -u -m zoomrl.rl3_cases
python -u scripts/rl3_archive.py
echo "CHECKED $(date -Is)"
