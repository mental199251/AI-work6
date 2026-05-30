#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"
MAX_TRIALS="${2:-6}"
python -m src.train.sweep_hparams --config configs/hparam_sweep.yaml --device "$DEVICE" --max-trials "$MAX_TRIALS"
