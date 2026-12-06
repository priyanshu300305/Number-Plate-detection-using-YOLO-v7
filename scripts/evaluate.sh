#!/usr/bin/env bash
# Precision / Recall / mAP@0.5 / mAP@0.5:0.95 on the held-out test split.
# Usage: scripts/evaluate.sh path/to/best.pt
set -e
cd "$(dirname "$0")/../yolov7"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python test.py --data ../data/plates.yaml --weights "$1" --img 640 --batch 32 \
  --conf 0.001 --iou 0.65 --task test --device 0 --name plate_eval
