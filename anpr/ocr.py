"""Plate text recognition + post-processing (tuned for Indian plates, e.g. JH01AB1234)."""
import re

ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8"}
IN_PLATE = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$")


def clean_plate(text: str):
    """Normalise OCR output. Returns (text, is_valid_indian_format)."""
    t = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    if len(t) in (9, 10):
        n_series = len(t) - 8                       # 1..2 series letters
        kinds = "LLDD" + "L" * n_series + "DDDD"
        fixed = "".join(
            (TO_LETTER.get(c, c) if k == "L" else TO_DIGIT.get(c, c)) for c, k in zip(t, kinds)
        )
        return fixed, bool(IN_PLATE.match(fixed))
    return t, bool(IN_PLATE.match(t))


def preprocess_crop(crop):
    import cv2
    h, w = crop.shape[:2]
    scale = max(1.0, 120 / max(h, 1))
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return cv2.bilateralFilter(gray, 7, 50, 50)


class PlateReader:
    def __init__(self, gpu=True):
        import easyocr  # lazy: heavy import
        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)

    def read(self, frame, box, pad=0.05):
        x1, y1, x2, y2 = box
        H, W = frame.shape[:2]
        px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
        crop = frame[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)]
        if crop.size == 0:
            return "", 0.0
        res = self.reader.readtext(preprocess_crop(crop), allowlist=ALLOW, detail=1, paragraph=False)
        if not res:
            return "", 0.0
        res.sort(key=lambda r: (r[0][0][1] // 20, r[0][0][0]))   # top-to-bottom, left-to-right (2-line plates)
        text = "".join(r[1] for r in res)
        conf = sum(r[2] for r in res) / len(res)
        return text, float(conf)
