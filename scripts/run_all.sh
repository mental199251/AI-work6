#!/usr/bin/env bash
set -euo pipefail
DEVICE="${1:-0}"

bash scripts/01_prepare_data.sh
bash scripts/02_train_sample_size.sh "$DEVICE"
bash scripts/03_train_augmentation.sh "$DEVICE"
bash scripts/04_hparam_sweep.sh "$DEVICE" 6
bash scripts/05_eval_iou_thresholds.sh "$DEVICE"
bash scripts/06_model_compare.sh "$DEVICE"
bash scripts/07_visualize.sh "$DEVICE"
