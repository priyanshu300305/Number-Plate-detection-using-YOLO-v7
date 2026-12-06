"""Split a labelled dataset into train/val/test in YOLO layout.

Input  : --src with images and labels (YOLO .txt, or Pascal VOC .xml with --voc)
Output : data/plates/{images,labels}/{train,val,test}

Preprocessing note: resizing/normalisation are done by YOLOv7's letterbox +
/255 at load time; augmentation (mosaic, HSV, flip, scale, mixup) is controlled
by the hyp file used in training.
"""
import argparse, random, shutil, xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

def voc_to_yolo(xml_path: Path):
    r = ET.parse(xml_path).getroot()
    w = float(r.find("size/width").text); h = float(r.find("size/height").text)
    lines = []
    for o in r.findall("object"):
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        lines.append(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return "\n".join(lines) + "\n"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with images + annotations (flat or images/ labels/)")
    ap.add_argument("--dst", default="data/plates")
    ap.add_argument("--voc", action="store_true", help="annotations are Pascal VOC xml")
    ap.add_argument("--split", nargs=3, type=float, default=[0.8, 0.1, 0.1])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    pairs = []
    for im in imgs:
        ext = ".xml" if a.voc else ".txt"
        cands = [im.with_suffix(ext), src / "labels" / (im.stem + ext), src / "annotations" / (im.stem + ext)]
        lab = next((c for c in cands if c.exists()), None)
        if lab: pairs.append((im, lab))
    if not pairs: raise SystemExit("No image/annotation pairs found.")

    random.Random(a.seed).shuffle(pairs)
    n = len(pairs); n_tr = int(n * a.split[0]); n_va = int(n * a.split[1])
    parts = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr + n_va], "test": pairs[n_tr + n_va:]}
    for name, items in parts.items():
        (dst / "images" / name).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / name).mkdir(parents=True, exist_ok=True)
        for im, lab in items:
            shutil.copy(im, dst / "images" / name / im.name)
            out = dst / "labels" / name / (im.stem + ".txt")
            if a.voc: out.write_text(voc_to_yolo(lab))
            else: shutil.copy(lab, out)
        print(f"{name}: {len(items)}")

if __name__ == "__main__":
    main()
