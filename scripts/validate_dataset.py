"""
Phase 2 — QA checks on a prepared dataset dir (default datasets/auv_props_v1/, or pass
--dataset auv_props_v2) before training.

Checks:
  - missing/corrupt images, missing/empty label files, invalid YOLO annotation lines
  - exact-duplicate images (byte hash) within and across splits
  - NEAR-duplicate images across splits (perceptual hash, catches visually-identical/
    near-adjacent frames that differ by re-encoding/compression, not just byte-identical)
  - train/val/test source-group leakage (same scene-group prefix appearing in >1 split)
  - SYNTHETIC PROVENANCE leakage: for every synthetic--<set>__* image in TRAIN, verify its
    manifest declares crop_source_split == "train" AND background_source_split == "train".
    This is the check that would have caught the v1 bug (synthetic train images built from
    val/test crops/backgrounds) — the exact-hash/group checks alone do NOT catch it, since
    composited images are pixel-modified, not byte-identical to their sources, and the
    scene-group check treats every synthetic image as one opaque group.
  - class balance, bbox size distribution

Run:
    .venv-perception/bin/python scripts/validate_dataset.py [--dataset auv_props_v2]
Writes a summary to reports/dataset_report.md (or a dataset-specific report if --dataset is
passed) and prints a pass/fail summary to stdout.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["gate", "buoy", "bins", "torpedo_board"]
PHASH_NEAR_DUP_THRESHOLD = 6  # hamming distance; empirically tight enough to avoid false
                              # positives on genuinely different frames of open water


def file_hash(path, block_size=1 << 16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def source_group(stem):
    # dest_stem in prepare_dataset.py is "<scene-group>__<original-stem>" where scene-group
    # is the exact same group prepare_dataset.py used to assign a split — checking leakage
    # at this granularity, not the coarser dataset-tag level.
    return stem.split("__")[0]


def check_synthetic_provenance(DS):
    """For every synthetic image merged into TRAIN, check its originating manifest.json
    declares train-only crop/background provenance. Returns list of violation strings."""
    violations = []
    train_lbl_dir = DS / "labels" / "train"
    synthetic_stems = [p.stem for p in train_lbl_dir.glob("synthetic--*__*.txt")]
    if not synthetic_stems:
        return violations

    # group by synthetic set name: "synthetic--<set_name>__<orig_name>"
    by_set = defaultdict(list)
    for stem in synthetic_stems:
        set_name = stem.split("__", 1)[0].removeprefix("synthetic--")
        by_set[set_name].append(stem)

    for set_name, stems in by_set.items():
        manifest_path = ROOT / "datasets" / "synthetic" / set_name / "manifest.json"
        if not manifest_path.exists():
            violations.append(
                f"synthetic set '{set_name}' ({len(stems)} images in train): no manifest.json "
                "found — cannot verify provenance, treating as FAIL"
            )
            continue
        manifest = json.loads(manifest_path.read_text())
        crop_split = manifest.get("crop_source_split")
        bg_split = manifest.get("background_source_split")
        if crop_split != "train" or bg_split != "train":
            violations.append(
                f"synthetic set '{set_name}' ({len(stems)} images in train): manifest "
                f"declares crop_source_split={crop_split!r}, "
                f"background_source_split={bg_split!r} — NOT train-only, this is leakage"
            )
    return violations


def phash_near_duplicates(DS, stats):
    """Perceptual-hash every image, bucket by split, and flag any pair across different
    splits within PHASH_NEAR_DUP_THRESHOLD hamming distance. O(n^2) within reasonable
    dataset sizes here since only cross-split comparisons against a handful of images
    matter in practice; images are already exact-dedup'd first so this catches
    near-identical/re-encoded frames, not exact copies."""
    hashes = {"train": [], "val": [], "test": []}
    for split in ("train", "val", "test"):
        for img_path in sorted((DS / "images" / split).glob("*.jpg")):
            try:
                with Image.open(img_path) as im:
                    hashes[split].append((imagehash.phash(im), img_path.name))
            except Exception:
                continue

    near_dups = []
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        for h1, n1 in hashes[s1]:
            for h2, n2 in hashes[s2]:
                if h1 - h2 <= PHASH_NEAR_DUP_THRESHOLD:
                    near_dups.append((s1, n1, s2, n2, int(h1 - h2)))
    return near_dups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="auv_props_v1", help="dataset dir name under datasets/")
    args = p.parse_args()
    DS = ROOT / "datasets" / args.dataset

    issues = []
    stats = {
        "images": {"train": 0, "val": 0, "test": 0},
        "corrupt_images": [],
        "missing_labels": [],
        "empty_labels": {"train": 0, "val": 0, "test": 0},
        "invalid_annotations": [],
        "class_counts": {s: {c: 0 for c in CLASSES} for s in ("train", "val", "test")},
        "bbox_areas": [],
    }

    hashes = defaultdict(list)  # hash -> [(split, filename), ...]
    group_splits = defaultdict(set)  # source group -> set of splits it appears in

    for split in ("train", "val", "test"):
        img_dir = DS / "images" / split
        lbl_dir = DS / "labels" / split
        for img_path in sorted(img_dir.glob("*.jpg")):
            stats["images"][split] += 1
            group_splits[source_group(img_path.stem)].add(split)

            try:
                with Image.open(img_path) as im:
                    im.verify()
                h = file_hash(img_path)
                hashes[h].append((split, img_path.name))
            except Exception as e:
                stats["corrupt_images"].append(str(img_path))
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats["missing_labels"].append(str(img_path))
                continue

            lines = lbl_path.read_text().splitlines()
            if not lines:
                stats["empty_labels"][split] += 1
                continue

            with Image.open(img_path) as im:
                w, h_px = im.size
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    stats["invalid_annotations"].append(f"{lbl_path}: bad field count: {line!r}")
                    continue
                cls_idx, xc, yc, bw, bh = parts
                cls_idx = int(cls_idx)
                xc, yc, bw, bh = map(float, (xc, yc, bw, bh))
                if not (0 <= cls_idx < len(CLASSES)):
                    stats["invalid_annotations"].append(f"{lbl_path}: bad class idx {cls_idx}")
                    continue
                if not all(0.0 <= v <= 1.0 for v in (xc, yc, bw, bh)):
                    stats["invalid_annotations"].append(f"{lbl_path}: out-of-range box {line!r}")
                    continue
                stats["class_counts"][split][CLASSES[cls_idx]] += 1
                stats["bbox_areas"].append((bw * w) * (bh * h_px))

    dup_groups = [v for v in hashes.values() if len(v) > 1]
    cross_split_dups = [g for g in dup_groups if len({s for s, _ in g}) > 1]
    leaking_groups = {g: splits for g, splits in group_splits.items() if len(splits) > 1}
    synthetic_violations = check_synthetic_provenance(DS)
    near_dups = phash_near_duplicates(DS, stats)

    print(f"=== Dataset validation: datasets/{args.dataset} ===")
    print("Image counts:", stats["images"])
    print("Corrupt images:", len(stats["corrupt_images"]))
    print("Missing label files:", len(stats["missing_labels"]))
    print("Empty label files (background images) per split:", stats["empty_labels"])
    print("Invalid annotation lines:", len(stats["invalid_annotations"]))
    for msg in stats["invalid_annotations"][:10]:
        print("  ", msg)
    print("Exact-duplicate image groups (any split):", len(dup_groups))
    print("Exact-duplicate images spanning >1 split (LEAKAGE):", len(cross_split_dups))
    for g in cross_split_dups[:10]:
        print("  ", g)
    print("Near-duplicate images spanning >1 split, phash<=%d (LEAKAGE):" % PHASH_NEAR_DUP_THRESHOLD,
          len(near_dups))
    for d in near_dups[:10]:
        print("  ", d)
    print("Source groups appearing in >1 split (LEAKAGE):", len(leaking_groups))
    for g, splits in list(leaking_groups.items())[:10]:
        print(f"   {g}: {splits}")
    print("Synthetic provenance violations (LEAKAGE):", len(synthetic_violations))
    for v in synthetic_violations:
        print("  ", v)
    print("Class counts per split:")
    for split in ("train", "val", "test"):
        print(f"  {split}: {stats['class_counts'][split]}")
    if stats["bbox_areas"]:
        areas = sorted(stats["bbox_areas"])
        n = len(areas)
        print(
            f"Bbox pixel-area distribution: min={areas[0]:.0f} "
            f"p50={areas[n // 2]:.0f} p95={areas[int(n * 0.95)]:.0f} max={areas[-1]:.0f}"
        )

    passed = not (
        stats["corrupt_images"] or stats["missing_labels"] or cross_split_dups
        or leaking_groups or synthetic_violations or near_dups
    )
    print("\nRESULT:", "PASS" if passed else "FAIL — see issues above")

    report_path = ROOT / "reports" / f"leakage_validation_{args.dataset}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(f"# Leakage validation — datasets/{args.dataset}\n\n")
        f.write(f"- Image counts: {stats['images']}\n")
        f.write(f"- Corrupt images: {len(stats['corrupt_images'])}\n")
        f.write(f"- Missing labels: {len(stats['missing_labels'])}\n")
        f.write(f"- Invalid annotation lines: {len(stats['invalid_annotations'])}\n")
        f.write(f"- Exact duplicates: {'FAIL' if cross_split_dups else 'PASS'} "
                f"({len(cross_split_dups)} cross-split)\n")
        f.write(f"- Near duplicates (phash<={PHASH_NEAR_DUP_THRESHOLD}): "
                f"{'FAIL' if near_dups else 'PASS'} ({len(near_dups)} cross-split pairs)\n")
        f.write(f"- Cross-video/source-group leakage: {'FAIL' if leaking_groups else 'PASS'} "
                f"({len(leaking_groups)} groups)\n")
        f.write(f"- Synthetic provenance leakage: {'FAIL' if synthetic_violations else 'PASS'} "
                f"({len(synthetic_violations)} violations)\n")
        for v in synthetic_violations:
            f.write(f"  - {v}\n")
        f.write(f"- Class counts per split: {stats['class_counts']}\n")
        f.write(f"- Result: {'PASS' if passed else 'FAIL'}\n")
    print(f"\nReport written to {report_path}")

    return passed


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
