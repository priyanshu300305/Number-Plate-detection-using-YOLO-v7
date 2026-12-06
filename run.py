"""Real-time number plate detection.

  python run.py --weights yolov7/runs/train/plate_yolov7/weights/best.pt --source 0 --show
  python run.py --weights best.pt --source traffic.mp4 --save out.mp4 --csv out/plates.csv
  python run.py --weights best.pt --source rtsp://user:pass@cam/stream --show
  python run.py --weights best.pt --source car.jpg --save car_out.jpg
"""
import argparse
from anpr.detector import PlateDetector
from anpr.pipeline import ANPRPipeline, run_source

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--source", default="0", help="image / video / webcam index / RTSP url")
ap.add_argument("--img-size", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.45)
ap.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
ap.add_argument("--no-ocr", action="store_true", help="detection only")
ap.add_argument("--ocr-every", type=int, default=3)
ap.add_argument("--save"); ap.add_argument("--csv"); ap.add_argument("--show", action="store_true")
a = ap.parse_args()

det = PlateDetector(a.weights, a.img_size, a.conf, a.iou, a.device)
reader = None
if not a.no_ocr:
    from anpr.ocr import PlateReader
    reader = PlateReader(gpu=det.device.type != "cpu")
run_source(ANPRPipeline(det, reader, a.ocr_every, csv_path=a.csv), a.source, a.save, a.show)
