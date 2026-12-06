"""Thin wrapper around the official YOLOv7 repo for plate localisation."""
import os, sys
from pathlib import Path
import numpy as np
import torch

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
YOLOV7_DIR = Path(__file__).resolve().parents[1] / "yolov7"


class PlateDetector:
    def __init__(self, weights, img_size=640, conf=0.25, iou=0.45, device=None, half=True):
        if not YOLOV7_DIR.exists():
            raise RuntimeError("yolov7/ not found - run ./setup.sh first")
        if str(YOLOV7_DIR) not in sys.path:
            sys.path.insert(0, str(YOLOV7_DIR))
        from models.experimental import attempt_load
        from utils.general import check_img_size

        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.half = half and self.device.type != "cpu"       # FP16 only on GPU
        self.model = attempt_load(weights, map_location=self.device)
        self.stride = int(self.model.stride.max())
        self.img_size = check_img_size(img_size, s=self.stride)
        if self.half:
            self.model.half()
        self.model.eval()
        self.conf, self.iou = conf, iou
        # warm-up so first real frame isn't slow
        z = torch.zeros(1, 3, self.img_size, self.img_size, device=self.device)
        with torch.no_grad():
            self.model(z.half() if self.half else z)

    @torch.no_grad()
    def detect(self, frame_bgr):
        """Returns list of ((x1,y1,x2,y2), confidence)."""
        from utils.datasets import letterbox
        from utils.general import non_max_suppression, scale_coords

        img = letterbox(frame_bgr, self.img_size, stride=self.stride)[0]
        img = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))  # BGR->RGB, HWC->CHW
        t = torch.from_numpy(img).to(self.device)
        t = (t.half() if self.half else t.float()) / 255.0
        pred = self.model(t.unsqueeze(0), augment=False)[0]
        det = non_max_suppression(pred, self.conf, self.iou)[0]
        out = []
        if det is not None and len(det):
            det[:, :4] = scale_coords(t.shape[1:], det[:, :4], frame_bgr.shape).round()
            for *xyxy, c, _ in det.tolist():
                out.append((tuple(int(v) for v in xyxy), float(c)))
        return out
