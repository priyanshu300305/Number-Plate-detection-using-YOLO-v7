"""Lightweight IoU tracker with confidence-weighted voting over OCR reads."""
from collections import defaultdict


def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class Track:
    def __init__(self, tid, box, frame_idx):
        self.id, self.box, self.first, self.last = tid, box, frame_idx, frame_idx
        self.votes = defaultdict(float)
        self.reads = 0

    def add_read(self, text, conf, valid):
        if text:
            self.votes[text] += conf * (2.0 if valid else 1.0)   # favour well-formed plates
        self.reads += 1

    @property
    def best(self):
        return max(self.votes, key=self.votes.get) if self.votes else ""


class PlateTracker:
    def __init__(self, iou_thr=0.3, max_age=15):
        self.iou_thr, self.max_age = iou_thr, max_age
        self.tracks, self.next_id = {}, 1

    def update(self, boxes, frame_idx):
        """boxes: list of xyxy. Returns (list of (Track, box) matched, list of expired Tracks)."""
        unmatched = set(range(len(boxes)))
        out = []
        pairs = sorted(
            ((iou(t.box, b), tid, i) for tid, t in self.tracks.items() for i, b in enumerate(boxes)),
            reverse=True,
        )
        used = set()
        for s, tid, i in pairs:
            if s < self.iou_thr: break
            if tid in used or i not in unmatched: continue
            used.add(tid); unmatched.discard(i)
            t = self.tracks[tid]; t.box, t.last = boxes[i], frame_idx
            out.append((t, boxes[i]))
        for i in unmatched:
            t = Track(self.next_id, boxes[i], frame_idx)
            self.tracks[self.next_id] = t; self.next_id += 1
            out.append((t, boxes[i]))
        expired = [t for t in self.tracks.values() if frame_idx - t.last > self.max_age]
        for t in expired: del self.tracks[t.id]
        return out, expired

    def flush(self):
        rest = list(self.tracks.values()); self.tracks.clear(); return rest
