#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"
WEIGHTS="${2:-runs/sample_size/sample_full_yolo11n/weights/best.pt}"

python -m src.visualize.draw_gt_pred --weights "$WEIGHTS" --split data/splits/test.txt --num 5 --device "$DEVICE"
python -m src.visualize.make_summary_figures
