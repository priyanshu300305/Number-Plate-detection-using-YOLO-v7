#!/usr/bin/env bash
# One-time setup: clone YOLOv7, download pretrained weights, make a 1-class config.
set -e
cd "$(dirname "$0")"

[ -d yolov7 ] || git clone https://github.com/WongKinYiu/yolov7.git
mkdir -p weights
cd yolov7

# 1-class (license_plate) model configs
for v in yolov7 yolov7-tiny; do
  sed 's/^nc: .*/nc: 1/' cfg/training/$v.yaml > cfg/training/$v-plate.yaml
done

# Pretrained COCO weights for fine-tuning
base=https://github.com/WongKinYiu/yolov7/releases/download/v0.1
[ -f yolov7_training.pt ]      || wget -q --show-progress $base/yolov7_training.pt
[ -f yolov7-tiny.pt ]          || wget -q --show-progress $base/yolov7-tiny.pt
echo "Done. Next: put data in data/raw, run scripts/prepare_dataset.py, then scripts/train.sh"
