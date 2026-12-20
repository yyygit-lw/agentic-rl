#!/usr/bin/env bash
set -euo pipefail
umask 077
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
python -u -m zoomrl.rl2_eval --seal
if [ "$#" -gt 0 ]; then
    while kill -0 "$1" 2>/dev/null; do sleep 20; done
fi
test -f runs/rl2/A-270000/s050/step.json
python -u -m zoomrl.rl2_eval --smoke
python -u -m zoomrl.rl2_eval
python -u -m zoomrl.rl2_stats --out runs/rl2/verified
python -u -m zoomrl.rl2_stats --out runs/rl2/recheck
cmp runs/rl2/verified/results.csv runs/rl2/recheck/results.csv
echo "CHECKED $(date -Is)"
python -u scripts/rl2_pack.py
