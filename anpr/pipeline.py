import csv, time
from datetime import datetime
from pathlib import Path
import cv2
from .tracker import PlateTracker

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ANPRPipeline:
    def __init__(self, detector, reader=None, ocr_every=3, max_reads=8, csv_path=None):
        self.det, self.reader = detector, reader
        self.ocr_every, self.max_reads = ocr_every, max_reads   # OCR budget per track (keeps FPS high)
        self.tracker = PlateTracker()
        self.csv_path, self._rows = csv_path, []
        self.frame_idx = 0

    def process(self, frame):
        dets = self.det.detect(frame)
        confs = {b: c for b, c in dets}
        matched, expired = self.tracker.update([b for b, _ in dets], self.frame_idx)
        for t, box in matched:
            if self.reader and t.reads < self.max_reads and (self.frame_idx - t.first) % self.ocr_every == 0:
                from .ocr import clean_plate
                raw, c = self.reader.read(frame, box)
                text, valid = clean_plate(raw)
                t.add_read(text, c, valid)
            label = f"{t.best or '...'} {confs[box]:.2f}"
            cv2.rectangle(frame, box[:2], box[2:], (0, 220, 0), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (box[0], box[1] - th - 8), (box[0] + tw + 4, box[1]), (0, 220, 0), -1)
            cv2.putText(frame, label, (box[0] + 2, box[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        for t in expired: self._log(t)
        self.frame_idx += 1
        return frame

    def _log(self, t):
        if t.best:
            self._rows.append([datetime.now().isoformat(timespec="seconds"), t.id, t.best,
                               round(t.votes[t.best], 3), t.first, t.last])

    def close(self):
        for t in self.tracker.flush(): self._log(t)
        if self.csv_path and self._rows:
            Path(self.csv_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["timestamp", "track_id", "plate", "score", "first_frame", "last_frame"])
                w.writerows(self._rows)
        return self._rows


def run_source(pipe, source, save=None, show=False):
    p = Path(str(source))
    if p.suffix.lower() in IMG_EXT:
        frame = cv2.imread(str(p)); assert frame is not None, f"cannot read {p}"
        out = pipe.process(frame)
        pipe.close()
        if save: cv2.imwrite(save, out)
        if show: cv2.imshow("ANPR", out); cv2.waitKey(0)
        return
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    assert cap.isOpened(), f"cannot open {source}"
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H)) if save else None
    n, t0 = 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            out = pipe.process(frame); n += 1
            fps = n / (time.time() - t0)
            cv2.putText(out, f"{fps:.1f} FPS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
            if writer: writer.write(out)
            if show:
                cv2.imshow("ANPR", out)
                if cv2.waitKey(1) & 0xFF == ord("q"): break
    finally:
        cap.release()
        if writer: writer.release()
        rows = pipe.close()
        print(f"{n} frames, {n / max(time.time() - t0, 1e-6):.1f} FPS avg, {len(rows)} plates logged")
