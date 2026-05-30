#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"
WEIGHTS="${2:-runs/sample_size/sample_full_yolo11n/weights/best.pt}"

python -m src.eval.eval_iou_thresholds \
  --weights "$WEIGHTS" \
  --split data/splits/test.txt \
  --thresholds 0.3 0.5 0.7 \
  --device "$DEVICE"
