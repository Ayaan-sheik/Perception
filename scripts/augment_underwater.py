"""
Phase 2 — synthetic data generation for the classes real data can't cover: `bins` and
`torpedo_board` have only 22 and 159 real instances respectively (all from one source,
see reports/dataset_report.md), too few to train on.

Approach: **compositing using real prop imagery**, not invented/geometric placeholders.
Prop crops are cut directly from the real, human-annotated beaverauv_transdec bounding
boxes (real photos of the actual RoboSub bins/torpedo board), then pasted with randomized
position/scale/rotation/partial-occlusion onto real underwater background frames, followed
by *modest*, realistic-range underwater degradation (color cast, contrast, blur, noise,
mild haze).

v2 fix (see reports/dataset_comparison.md): v1 pulled crops from *every* beaverauv source
image regardless of split, and pooled backgrounds from train+val+test alike. Since these
synthetic images are merged into TRAIN only, that meant train images were built from val/
test pixel content — a real leakage bug, not just a domain-overlap concern. v2 restricts
both crop sources and background sources to images whose split (per
datasets/auv_props_v1/labels/<split>/) is `train`, and records full provenance
(crop_source_image, crop_source_split, background_source_split) per generated image so a
validator can verify this mechanically rather than trusting the docstring.

This is still synthetic data (the object placement and the specific
background/object pairing did not occur in reality) and is labeled as such — but the
object pixels themselves are real prop photography, not hand-built shapes, per the
requirement to avoid training on arbitrary placeholders. See `manifest.json` in the output
dir and reports/dataset_report.md for exactly what's approximated.

Run:
    .venv-perception/bin/python scripts/augment_underwater.py --n-images 400

Output: datasets/synthetic/bins_torpedo_v2/{images,labels}/ + manifest.json — kept
separate from datasets/auv_props_v1/ until scripts/prepare_dataset.py --include-synthetic
merges it in (a deliberate, visible step, not silent).
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets" / "auv_props_v1"
RAW = ROOT / "datasets" / "raw"
OUT = ROOT / "datasets" / "synthetic" / "bins_torpedo_v2"
CLASSES = ["gate", "buoy", "bins", "torpedo_board"]
RARE_CLASS_IDS = {2: "bins", 3: "torpedo_board"}
SEED = 42


def _beaverauv_split_of_stem():
    """Map each beaverauv source image stem -> the split it was assigned to in
    datasets/auv_props_v1 (via the '<group>__<stem>' destination filename convention
    prepare_dataset.py uses). Used to restrict synthetic-source material to TRAIN only."""
    split_of_stem = {}
    for split in ("train", "val", "test"):
        for img_path in (DS / "images" / split).glob("beaverauv--*__*.jpg"):
            orig_stem = img_path.stem.split("__", 1)[1]
            split_of_stem[orig_stem] = split
    return split_of_stem


def collect_real_crops(allowed_split="train"):
    """Crop every bins/torpedo_board box out of the beaverauv source images whose
    destination split is `allowed_split` (using the ORIGINAL pixel-space XML annotations,
    before YOLO normalization, for max crop fidelity). Returns
    {class_name: [(BGR crop, source_stem), ...]}."""
    import xml.etree.ElementTree as ET

    CLASS_MAP = {
        "bin": "bins", "bin_cover": "bins",
        "torpedo_hole": "torpedo_board", "torpedo_target": "torpedo_board", "torpedo_cover": "torpedo_board",
    }
    ds_dir = RAW / "beaverauv_transdec"
    split_of_stem = _beaverauv_split_of_stem()
    crops = {"bins": [], "torpedo_board": []}
    skipped_non_train = 0

    for xml_path in sorted((ds_dir / "Annotations").glob("*.xml")):
        stem = xml_path.stem
        if split_of_stem.get(stem) != allowed_split:
            if stem in split_of_stem:
                skipped_non_train += 1
            continue
        img_path = ds_dir / "Images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        tree = ET.parse(xml_path)
        for obj in tree.getroot().findall("object"):
            name = obj.findtext("name")
            target = CLASS_MAP.get(name)
            if target is None:
                continue
            bb = obj.find("bndbox")
            xmin, ymin = int(float(bb.findtext("xmin"))), int(float(bb.findtext("ymin")))
            xmax, ymax = int(float(bb.findtext("xmax"))), int(float(bb.findtext("ymax")))
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(w, xmax), min(h, ymax)
            if xmax - xmin < 6 or ymax - ymin < 6:
                continue  # too small to be a usable source crop
            crops[target].append((img[ymin:ymax, xmin:xmax].copy(), stem))

    print(f"  (skipped {skipped_non_train} beaverauv images outside split={allowed_split!r} "
          "for crop sourcing)")
    return crops


def collect_background_pool(allowed_split="train"):
    """Real underwater frames with NO annotated prop at all (empty label file), restricted
    to `allowed_split` so synthetic TRAIN images never use a val/test background."""
    backgrounds = []
    img_dir = DS / "images" / allowed_split
    lbl_dir = DS / "labels" / allowed_split
    for lbl_path in lbl_dir.glob("*.txt"):
        if lbl_path.stat().st_size == 0:
            img_path = img_dir / f"{lbl_path.stem}.jpg"
            if img_path.exists():
                backgrounds.append(img_path)
    return backgrounds


def paste_with_feather(bg, crop, cx, cy, scale, angle, feather_px=4):
    """Paste `crop` onto `bg` centered at (cx, cy) pixel coords, with a soft rectangular
    alpha feather so the composite edge isn't a hard cut."""
    ch, cw = crop.shape[:2]
    new_w, new_h = max(4, int(cw * scale)), max(4, int(ch * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if angle != 0:
        M = cv2.getRotationMatrix2D((new_w / 2, new_h / 2), angle, 1.0)
        resized = cv2.warpAffine(resized, M, (new_w, new_h), borderMode=cv2.BORDER_REFLECT)

    alpha = np.ones((new_h, new_w), dtype=np.float32)
    alpha[:feather_px, :] *= np.linspace(0, 1, feather_px)[:, None]
    alpha[-feather_px:, :] *= np.linspace(1, 0, feather_px)[:, None]
    alpha[:, :feather_px] *= np.linspace(0, 1, feather_px)[None, :]
    alpha[:, -feather_px:] *= np.linspace(1, 0, feather_px)[None, :]

    bh, bw = bg.shape[:2]
    x1, y1 = int(cx - new_w / 2), int(cy - new_h / 2)
    x2, y2 = x1 + new_w, y1 + new_h
    if x1 < 0 or y1 < 0 or x2 > bw or y2 > bh:
        return None  # would go out of frame; caller retries with a smaller/repositioned box

    roi = bg[y1:y2, x1:x2].astype(np.float32)
    blended = roi * (1 - alpha[..., None]) + resized.astype(np.float32) * alpha[..., None]
    bg[y1:y2, x1:x2] = blended.astype(np.uint8)
    return (x1, y1, x2, y2)


def apply_underwater_degradation(img, rng):
    """Modest, realistic-range underwater-style degradation. Ranges deliberately kept away
    from extremes per the task brief ("do not apply every augmentation at maximum
    strength")."""
    img = img.astype(np.float32)

    # Blue/green color cast (water absorbs red first) — attenuate red channel modestly.
    red_atten = rng.uniform(0.75, 0.95)
    img[..., 2] *= red_atten  # BGR: index 2 is red

    # Mild contrast reduction (haze/scatter flattens contrast).
    contrast = rng.uniform(0.8, 1.0)
    mean = img.mean()
    img = (img - mean) * contrast + mean

    # Slight brightness shift.
    img += rng.uniform(-15, 15)

    img = np.clip(img, 0, 255).astype(np.uint8)

    # Gaussian blur (mild — turbidity softening, not defocus).
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)

    # Gaussian sensor noise, modest sigma.
    if rng.random() < 0.6:
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(3, 10), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Very mild haze: blend toward a flat blue-green veil at low alpha.
    if rng.random() < 0.4:
        veil = np.full_like(img, (150, 130, 90), dtype=np.uint8)  # BGR blue-green veil
        alpha = rng.uniform(0.05, 0.15)
        img = cv2.addWeighted(img, 1 - alpha, veil, alpha, 0)

    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-images", type=int, default=400)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    rng = random.Random(args.seed)

    crops = collect_real_crops(allowed_split="train")
    backgrounds = collect_background_pool(allowed_split="train")
    print(f"Real crops available (train-only): bins={len(crops['bins'])} "
          f"torpedo_board={len(crops['torpedo_board'])}")
    print(f"Background pool (train-only): {len(backgrounds)} real prop-free frames")

    if not backgrounds or not (crops["bins"] or crops["torpedo_board"]):
        raise RuntimeError("Missing crops or backgrounds — run prepare_dataset.py first.")

    (OUT / "images").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)

    manifest = {
        "description": "v2: Synthetic (compositing) data: real bins/torpedo_board crops "
        "from beaverauv_transdec pasted onto real underwater background frames, with "
        "underwater-style degradation applied. NOT real detections — object "
        "placement/pairing is synthetic even though the object pixels are real photography. "
        "Both crop sources and background sources are restricted to images whose "
        "auv_props_v1 split is TRAIN (see _beaverauv_split_of_stem) — this fixes a v1 bug "
        "where crops/backgrounds were pulled from val/test images too, leaking their "
        "content into a train-only synthetic set. Every image below records its exact "
        "crop_source_stem/crop_source_split and background_source/background_source_split "
        "for provenance verification (see scripts/validate_dataset.py).",
        "seed": args.seed,
        "crop_source_split": "train",
        "background_source_split": "train",
        "images": [],
    }

    n_written = 0
    attempts = 0
    while n_written < args.n_images and attempts < args.n_images * 5:
        attempts += 1
        bg_path = rng.choice(backgrounds)
        bg = cv2.imread(str(bg_path))
        if bg is None:
            continue
        bh, bw = bg.shape[:2]
        canvas = bg.copy()

        n_objects = rng.choice([1, 1, 1, 2])  # mostly one prop per scene, occasionally two
        boxes = []
        crop_sources_used = []
        for _ in range(n_objects):
            cls_name = rng.choice([c for c in ("bins", "torpedo_board") if crops[c]])
            crop, crop_stem = rng.choice(crops[cls_name])
            scale = rng.uniform(0.6, 1.8)
            angle = rng.uniform(-12, 12)
            cw_est = crop.shape[1] * scale
            ch_est = crop.shape[0] * scale
            cx = rng.uniform(cw_est / 2, bw - cw_est / 2) if bw > cw_est else bw / 2
            cy = rng.uniform(ch_est / 2, bh - ch_est / 2) if bh > ch_est else bh / 2

            result = paste_with_feather(canvas, crop, cx, cy, scale, angle)
            if result is None:
                continue
            x1, y1, x2, y2 = result
            xc, yc = (x1 + x2) / 2 / bw, (y1 + y2) / 2 / bh
            box_w, box_h = (x2 - x1) / bw, (y2 - y1) / bh
            boxes.append((CLASSES.index(cls_name), xc, yc, box_w, box_h))
            crop_sources_used.append(crop_stem)

        if not boxes:
            continue

        canvas = apply_underwater_degradation(canvas, rng)

        out_name = f"synth_{n_written:05d}"
        cv2.imwrite(str(OUT / "images" / f"{out_name}.jpg"), canvas)
        with open(OUT / "labels" / f"{out_name}.txt", "w") as f:
            for cls, xc, yc, bw_, bh_ in boxes:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {bw_:.6f} {bh_:.6f}\n")

        manifest["images"].append({
            "name": out_name,
            "background_source": str(bg_path.relative_to(ROOT)),
            "background_source_split": "train",
            "crop_source_stems": crop_sources_used,
            "crop_source_split": "train",
            "n_objects": len(boxes),
        })
        n_written += 1

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {n_written} synthetic images to {OUT} ({attempts} attempts)")


if __name__ == "__main__":
    main()
