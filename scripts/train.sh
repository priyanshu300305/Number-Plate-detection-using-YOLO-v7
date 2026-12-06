#!/usr/bin/env bash
# Fine-tune COCO-pretrained YOLOv7 on license plates.
# Usage: scripts/train.sh [yolov7|yolov7-tiny] [epochs] [batch]
set -e
cd "$(dirname "$0")/../yolov7"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1   # YOLOv7 checkpoints need full unpickling on torch>=2.6

V=${1:-yolov7}; EPOCHS=${2:-100}; BATCH=${3:-16}
WEIGHTS=yolov7_training.pt; [ "$V" = "yolov7-tiny" ] && WEIGHTS=yolov7-tiny.pt

python train.py --workers 8 --device 0 --batch-size "$BATCH" --epochs "$EPOCHS" \
  --data ../data/plates.yaml --img 640 640 \
  --cfg cfg/training/$V-plate.yaml --weights $WEIGHTS \
  --hyp data/hyp.scratch.custom.yaml --name plate_$V
# best weights -> yolov7/runs/train/plate_$V/weights/best.pt
