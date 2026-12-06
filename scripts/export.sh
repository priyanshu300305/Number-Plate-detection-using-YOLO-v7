#!/usr/bin/env bash
# Optimisation: export to ONNX (then TensorRT with trtexec on the target device).
# Usage: scripts/export.sh path/to/best.pt
set -e
cd "$(dirname "$0")/../yolov7"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
python export.py --weights "$1" --grid --simplify --img-size 640 640
# TensorRT (Jetson / NVIDIA GPU):
#   trtexec --onnx=best.onnx --saveEngine=best.engine --fp16
