"""
Phase 2 — render a grid of annotated sample images per split into reports/, so dataset
correctness (box alignment, class remapping) can be checked visually rather than assumed.

Run:
    .venv-perception/bin/python scripts/visualize_dataset.py
"""

import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets" / "auv_props_v1"
OUT = ROOT / "reports" / "dataset_samples"
CLASSES = ["gate", "buoy", "bins", "torpedo_board"]
COLORS = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255)]
SAMPLES_PER_SPLIT = 12
SEED = 42


def draw(img_path, lbl_path):
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            cls, xc, yc, bw, bh = line.split()
            cls = int(cls)
            xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
            x1, y1 = int(xc - bw / 2), int(yc - bh / 2)
            x2, y2 = int(xc + bw / 2), int(yc + bh / 2)
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, CLASSES[cls], (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    for split in ("train", "val", "test"):
        img_dir = DS / "images" / split
        lbl_dir = DS / "labels" / split
        all_imgs = sorted(img_dir.glob("*.jpg"))

        # Prefer showing labeled (non-empty) images so samples are actually informative.
        labeled = [p for p in all_imgs if (lbl_dir / f"{p.stem}.txt").read_text().strip()]
        pool = labeled if labeled else all_imgs
        sample = rng.sample(pool, min(SAMPLES_PER_SPLIT, len(pool)))

        split_dir = OUT / split
        split_dir.mkdir(exist_ok=True)
        for img_path in sample:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            annotated = draw(img_path, lbl_path)
            cv2.imwrite(str(split_dir / img_path.name), annotated)

        print(f"{split}: wrote {len(sample)} annotated samples to {split_dir}")


if __name__ == "__main__":
    main()
