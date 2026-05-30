#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"
python -m src.train.run_model_compare --config configs/model_compare.yaml --device "$DEVICE"
