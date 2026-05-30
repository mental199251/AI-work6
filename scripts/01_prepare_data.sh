#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PWD}:${PYTHONPATH:-}"

python -m src.dataset.download_voc2007 --root data/raw
python -m src.dataset.voc_to_yolo --voc-dir data/raw/VOCdevkit/VOC2007 --out-dir data/yolo
python -m src.dataset.build_small_subset --size 400 --seed 42
python -m src.dataset.dataset_check
