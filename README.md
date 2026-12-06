# Real-Time Number Plate Detection using YOLOv7

Detects license plates in images / video / webcam / RTSP streams with a fine-tuned **YOLOv7**,
tracks them across frames, reads the text with OCR, and logs results to CSV.

```
Frame ─► YOLOv7 (plate boxes) ─► IoU tracker ─► crop ─► CLAHE ─► EasyOCR ─► format fix ─► per-track voting ─► CSV
```

## Project ↔ methodology mapping
| Step | Where |
|---|---|
| Data collection | Any plate dataset (see below) – put in `data/raw/` |
| Preprocessing | `scripts/prepare_dataset.py` (split, VOC→YOLO); resize/normalise via YOLOv7 letterbox; augmentation via `hyp.scratch.custom.yaml` |
| Model selection / training / fine-tuning | `scripts/train.sh` – COCO-pretrained `yolov7` or `yolov7-tiny`, 1 class |
| Integration | `run.py`, `anpr/` (detector, tracker, OCR, pipeline) |
| Evaluation | `scripts/evaluate.sh` → precision, recall, mAP@.5, mAP@.5:.95 |
| Optimisation | FP16 inference (auto on GPU), `yolov7-tiny`, OCR budget per track, ONNX/TensorRT via `scripts/export.sh` |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # install a CUDA build of torch from pytorch.org for GPU
./setup.sh                               # clones YOLOv7 + downloads pretrained weights

# 1. data  (YOLO .txt labels, or add --voc for Pascal-VOC .xml)
python scripts/prepare_dataset.py --src data/raw

# 2. train / evaluate
scripts/train.sh yolov7 100 16           # or: scripts/train.sh yolov7-tiny 100 32
scripts/evaluate.sh yolov7/runs/train/plate_yolov7/weights/best.pt

# 3. run
python run.py --weights yolov7/runs/train/plate_yolov7/weights/best.pt --source 0 --show
python run.py --weights best.pt --source traffic.mp4 --save out.mp4 --csv out/plates.csv

# tests
pytest -q
```

## Datasets
Kaggle "Car License Plate Detection" (VOC xml, 433 imgs – good for a first run), Roboflow Universe
"license plate" sets (export in *YOLOv7* format), CCPD (Chinese plates), or your own camera footage.
For the best accuracy on Indian roads, add local footage: night, rain, motion blur, two-wheelers, angled plates.

## Notes
- OCR post-processing assumes Indian format `SS DD LL(L) NNNN` and fixes O/0, I/1, S/5, B/8 by position;
  edit `anpr/ocr.py` for other countries.
- Per-track voting over several frames is the biggest accuracy boost for OCR; tune `--ocr-every` for speed.
- Weights load with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (set automatically) because YOLOv7 predates torch 2.6.
  If YOLOv7's own scripts hit NumPy errors (`np.int`), use `numpy<1.24` in a dedicated venv.
- Typical speed: ~100+ FPS detection on an RTX-class GPU with FP16; use `yolov7-tiny` + TensorRT on Jetson.
- Plate data is personal data: deploy with appropriate legal authorisation, retention limits and access control.
