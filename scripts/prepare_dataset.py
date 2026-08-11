"""
Phase 2 — merge raw source datasets (datasets/raw/*) into the unified YOLO dataset
datasets/auv_props_v1/, remapped onto our 4 target classes and split by *scene/video
source*, not by individual frame, so adjacent frames never cross a train/val/test
boundary.

Target classes (final index order):
    0 gate
    1 buoy           (RoboSub competition prop currently called "buoy", not "flares" —
                       see reports/dataset_report.md for why the class name was corrected
                       from the original "flares" spec to match actual RoboSub terminology)
    2 bins
    3 torpedo_board

Sources merged (see reports/dataset_report.md for full provenance/license detail):
    - datasets/raw/beaverauv_transdec         (MIT, real, VOC-XML, pixel boxes)
    - datasets/raw/roboflow_duke-robotics-club-2023_robosub-2023  (CC BY 4.0, real, YOLO)
    - datasets/raw/roboflow_robocats-mcupa_robosub-2024           (Public Domain, real, YOLO)
    - datasets/raw/roboflow_robosub-2022_robosub-2022-dataset     (CC BY 4.0, real, YOLO)

Scene/source grouping heuristic (used only to keep near-duplicate/adjacent frames on the
same side of a split — documented, not hidden):
    - Duke filenames encode the source video: "<video-id>_mov_frame_NNNNN..." -> group
      is the video-id.
    - RoboSub-2022 filenames encode source like "2020-frameNNN" or "2021-11-13-gate_..."
      -> group is the text prefix before the frame number.
    - beaverauv / Robocats filenames are bare sequential numeric IDs with no recorded
      video grouping. We bin them into blocks of 100 consecutive IDs as a pseudo-scene
      group (frame-extraction tools emit sequential IDs per capture session, so nearby
      IDs are very likely temporally adjacent/near-duplicate frames). This is an
      approximation, not ground truth — documented here and in the dataset report.

Run:
    .venv-perception/bin/python scripts/prepare_dataset.py
    .venv-perception/bin/python scripts/prepare_dataset.py --out auv_props_v2 \
        --include-synthetic datasets/synthetic/bins_torpedo_v2

--include-synthetic merges a synthetic set (as produced by scripts/augment_underwater.py)
into the TRAIN split only, copying its images/labels alongside the real ones. This step
previously existed only in a docstring, not in code — the on-disk v1 dataset's 400
synthetic images were merged by an undocumented manual step. It's implemented properly
here for reproducibility.
"""

import argparse
import random
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets" / "raw"

TARGET_CLASSES = ["gate", "buoy", "bins", "torpedo_board"]
CLASS_IDX = {c: i for i, c in enumerate(TARGET_CLASSES)}

# source class name -> target class name, or None to drop the instance entirely
CLASS_MAP = {
    # beaverauv_transdec
    "qual_gate": "gate",
    "buoy_red": "buoy",
    "buoy_green": "buoy",
    "buoy_yellow": "buoy",
    "bin": "bins",
    "bin_cover": "bins",
    "torpedo_hole": "torpedo_board",
    "torpedo_target": "torpedo_board",
    "torpedo_cover": "torpedo_board",
    "channel": None,
    "object_pickup": None,
    "object_dropoff": None,
    # duke robosub-2023
    "buoy_abydos_serpenscaput": "buoy",
    "buoy_abydos_taurus": "buoy",
    "buoy_earth_auriga": "buoy",
    "buoy_earth_cetus": "buoy",
    "gate_abydos": "gate",
    "gate_earth": "gate",
    # robocats robosub-2024
    "green_bouy": "buoy",
    "red_bouy": "buoy",
    "yellow_bouy": "buoy",
    # robosub-2022-dataset
    "gate": "gate",
    "gate_side": "gate",
    "gate_tick": "gate",
    "gate_top": "gate",
}

SEED = 42
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def group_for_filename(dataset_tag, stem):
    m = re.match(r"(.+?)_mov_frame_\d+", stem)
    if m:
        return f"{dataset_tag}:{m.group(1)}"
    m = re.match(r"([a-zA-Z0-9\-]+?)[-_]frame\d+", stem)
    if m:
        return f"{dataset_tag}:{m.group(1)}"
    m = re.match(r"(\d+)", stem)
    if m:
        block = int(m.group(1)) // 100
        return f"{dataset_tag}:block{block}"
    return f"{dataset_tag}:{stem}"  # fallback: its own group (no grouping info available)


def load_beaverauv():
    """VOC-style XML with pixel bndbox -> list of (image_path, dataset_tag, group, [(cls, xc,yc,w,h)])."""
    ds_dir = RAW / "beaverauv_transdec"
    items = []
    for xml_path in sorted((ds_dir / "Annotations").glob("*.xml")):
        stem = xml_path.stem
        img_path = ds_dir / "Images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            continue
        tree = ET.parse(xml_path)
        boxes = []
        for obj in tree.getroot().findall("object"):
            name = obj.findtext("name")
            target = CLASS_MAP.get(name)
            if target is None:
                continue
            bb = obj.find("bndbox")
            xmin, ymin = float(bb.findtext("xmin")), float(bb.findtext("ymin"))
            xmax, ymax = float(bb.findtext("xmax")), float(bb.findtext("ymax"))
            xc = ((xmin + xmax) / 2) / w
            yc = ((ymin + ymax) / 2) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            boxes.append((CLASS_IDX[target], xc, yc, bw, bh))
        group = group_for_filename("beaverauv", stem)
        items.append((img_path, group, boxes))
    return items


def load_yolo_source(dataset_dir_name, tag):
    """Roboflow YOLO export: merge its train/valid/test back together (we redo the split
    ourselves by scene group), remapping class indices via its data.yaml names list."""
    ds_dir = RAW / dataset_dir_name
    yaml_text = (ds_dir / "data.yaml").read_text()
    names_line = re.search(r"names:\s*\[(.*?)\]", yaml_text, re.S)
    src_names = [n.strip().strip("'\"") for n in names_line.group(1).split(",")]

    items = []
    for split in ("train", "valid", "test"):
        img_dir = ds_dir / split / "images"
        lbl_dir = ds_dir / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = []
            if lbl_path.exists():
                for line in lbl_path.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    src_idx, xc, yc, bw, bh = parts
                    src_name = src_names[int(src_idx)]
                    target = CLASS_MAP.get(src_name)
                    if target is None:
                        continue
                    boxes.append((CLASS_IDX[target], float(xc), float(yc), float(bw), float(bh)))
            group = group_for_filename(tag, img_path.stem)
            items.append((img_path, group, boxes))
    return items


RARE_CLASSES = {"bins", "torpedo_board"}


def _split_group_list(groups, seed):
    rng = random.Random(seed)
    groups = sorted(groups)
    rng.shuffle(groups)
    n = len(groups)

    # With very few groups (e.g. rare-class groups), a ratio-based split can starve val/test
    # entirely. Round-robin one group per split instead so every split gets representation.
    if 0 < n <= 3:
        order = ["train", "val", "test"]
        return {g: order[i % 3] for i, g in enumerate(groups)}

    n_train = int(n * SPLIT_RATIOS["train"])
    n_val = max(1, int(n * SPLIT_RATIOS["val"])) if n >= 3 else (1 if n > 1 else 0)
    out = {}
    for i, g in enumerate(groups):
        if i < n_train:
            out[g] = "train"
        elif i < n_train + n_val:
            out[g] = "val"
        else:
            out[g] = "test"
    return out


def assign_splits(items, seed=SEED):
    """Split by scene group (never by individual frame), stratified two ways:

    1. Groups containing any RARE_CLASSES instance (bins/torpedo_board — only present in
       one small source dataset) are split separately from the rest so rare classes still
       get train/val/test representation instead of a random shuffle dumping them all in
       one split.
    2. The remaining groups are stratified **per source dataset tag** (duke2023,
       robocats2024, robosub2022, beaverauv), each ratio-split independently, then merged.
       Without this, a global shuffle can (and did, in the first cut of this dataset —
       see reports/failure_analysis.md) put nearly all of one source's images in `test`
       and almost none in `train`. Since e.g. Duke's gate glyphs and beaverauv/Robocats'
       physical PVC gates are visually distinct designs sharing one `gate` label, that
       imbalance silently created a train/test domain mismatch rather than a leakage
       problem — per-source stratification prevents it.
    """
    group_has_rare = {}
    group_source_tag = {}
    all_groups = set()
    for _, g, boxes in items:
        all_groups.add(g)
        group_source_tag[g] = g.split(":")[0]
        if any(TARGET_CLASSES[c] in RARE_CLASSES for c, *_ in boxes):
            group_has_rare[g] = True

    rare_groups = set(group_has_rare)
    common_groups = all_groups - rare_groups

    split_of_group = {}
    split_of_group.update(_split_group_list(rare_groups, seed))

    source_tags = sorted({group_source_tag[g] for g in common_groups})
    for i, tag in enumerate(source_tags):
        tag_groups = {g for g in common_groups if group_source_tag[g] == tag}
        split_of_group.update(_split_group_list(tag_groups, seed + 1 + i))
    return split_of_group


def merge_synthetic(out_dir, synthetic_dir):
    """Copy a synthetic set's images/labels into out_dir's TRAIN split only. Refuses to
    proceed if the synthetic set's manifest doesn't declare train-only provenance (fixed in
    bins_torpedo_v2 — see scripts/augment_underwater.py)."""
    import json

    synthetic_dir = Path(synthetic_dir)
    manifest_path = synthetic_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        crop_split = manifest.get("crop_source_split")
        bg_split = manifest.get("background_source_split")
        if crop_split != "train" or bg_split != "train":
            raise RuntimeError(
                f"Refusing to merge {synthetic_dir}: manifest does not declare train-only "
                f"provenance (crop_source_split={crop_split!r}, "
                f"background_source_split={bg_split!r}). This is the leakage bug v2 fixes — "
                "regenerate with scripts/augment_underwater.py."
            )
    else:
        print(f"WARNING: {manifest_path} not found — cannot verify train-only provenance, "
              "merging anyway (legacy synthetic set).")

    img_dir, lbl_dir = synthetic_dir / "images", synthetic_dir / "labels"
    dest_img_dir, dest_lbl_dir = out_dir / "images" / "train", out_dir / "labels" / "train"
    n = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        dest_stem = f"synthetic--{synthetic_dir.name}__{img_path.stem}"
        shutil.copyfile(img_path, dest_img_dir / f"{dest_stem}.jpg")
        shutil.copyfile(lbl_path, dest_lbl_dir / f"{dest_stem}.txt")
        n += 1
    print(f"Merged {n} synthetic images from {synthetic_dir} into {out_dir}/train")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="auv_props_v1", help="output dataset dir name under datasets/")
    p.add_argument("--include-synthetic", default=None,
                    help="path to a synthetic set dir (e.g. datasets/synthetic/bins_torpedo_v2) "
                         "to merge into the TRAIN split only")
    args = p.parse_args()

    OUT = ROOT / "datasets" / args.out
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_items = []
    all_items += load_beaverauv()
    all_items += load_yolo_source("roboflow_duke-robotics-club-2023_robosub-2023", "duke2023")
    all_items += load_yolo_source("roboflow_robocats-mcupa_robosub-2024", "robocats2024")
    all_items += load_yolo_source("roboflow_robosub-2022_robosub-2022-dataset", "robosub2022")

    split_of_group = assign_splits(all_items)

    counts = {"train": 0, "val": 0, "test": 0}
    class_counts = {split: {c: 0 for c in TARGET_CLASSES} for split in ("train", "val", "test")}
    used_stems = set()

    for img_path, group, boxes in all_items:
        split = split_of_group[group]
        # Embed the full scene group (not just the dataset tag) in the destination filename
        # so validate_dataset.py can verify true leakage at the same granularity actually
        # used for splitting, and so filenames stay unique across sources.
        dest_stem = f"{group.replace(':', '--')}__{img_path.stem}"
        if dest_stem in used_stems:
            continue
        used_stems.add(dest_stem)

        dest_img = OUT / "images" / split / f"{dest_stem}.jpg"
        dest_lbl = OUT / "labels" / split / f"{dest_stem}.txt"
        shutil.copyfile(img_path, dest_img)
        with open(dest_lbl, "w") as f:
            for cls, xc, yc, bw, bh in boxes:
                f.write(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
                class_counts[split][TARGET_CLASSES[cls]] += 1
        counts[split] += 1

    data_yaml = OUT / "data.yaml"
    data_yaml.write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(TARGET_CLASSES)}\n"
        f"names: {TARGET_CLASSES}\n"
    )

    print("Image counts per split:", counts)
    print("Box counts per class per split:")
    for split in ("train", "val", "test"):
        print(f"  {split}: {class_counts[split]}")
    print(f"data.yaml written to {data_yaml}")

    if args.include_synthetic:
        merge_synthetic(OUT, args.include_synthetic)


if __name__ == "__main__":
    main()
