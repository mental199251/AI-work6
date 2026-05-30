#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"

python -m src.train.train_yolo --config configs/train_sample_small.yaml --device "$DEVICE"
python -m src.eval.eval_ultralytics \
  --weights runs/sample_size/sample_small_yolo11n/weights/best.pt \
  --data data/yolo/voc2007_small400.yaml --split test --device "$DEVICE" \
  --out runs/sample_size/sample_small_yolo11n/eval_test.json

python -m src.train.train_yolo --config configs/train_sample_full.yaml --device "$DEVICE"
python -m src.eval.eval_ultralytics \
  --weights runs/sample_size/sample_full_yolo11n/weights/best.pt \
  --data data/yolo/voc2007_full.yaml --split test --device "$DEVICE" \
  --out runs/sample_size/sample_full_yolo11n/eval_test.json

python -m src.eval.collect_results
