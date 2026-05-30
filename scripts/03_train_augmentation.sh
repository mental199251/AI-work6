#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"
DEVICE="${1:-0}"

for cfg in configs/train_aug_off.yaml configs/train_aug_default.yaml configs/train_aug_strong.yaml; do
  python -m src.train.train_yolo --config "$cfg" --device "$DEVICE"
done

for run in aug_off_yolo11n_small400 aug_default_yolo11n_small400 aug_strong_yolo11n_small400; do
  python -m src.eval.eval_ultralytics \
    --weights "runs/augmentation/${run}/weights/best.pt" \
    --data data/yolo/voc2007_small400.yaml --split test --device "$DEVICE" \
    --out "runs/augmentation/${run}/eval_test.json"
done

python -m src.eval.collect_results
