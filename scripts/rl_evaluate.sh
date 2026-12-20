#!/usr/bin/env bash
set -eu -o pipefail
umask 077
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
test -f runs/rl1/A/s200/step.json
test -f runs/rl1/B/s200/step.json
python -u -m zoomrl.rl_eval --smoke
python -u -m zoomrl.rl_eval
python -u -m zoomrl.rl_metrics --out runs/rl1/summary
python -u -m zoomrl.rl_proof
python -u -m zoomrl.rl_proof --reload A
python -u -m zoomrl.rl_proof --reload B
python -u -m zoomrl.rl_metrics --out runs/rl1/recheck
cmp runs/rl1/summary/results.csv runs/rl1/recheck/results.csv
echo "verified $(date -Is)"
