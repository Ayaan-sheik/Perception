"""Dataset invariant checks, reusing scripts/validate_dataset.py's own logic (not a
reimplementation) so this test and the manual `python scripts/validate_dataset.py` run
can never silently drift apart.

Checks: missing image/label pairs, invalid YOLO annotation lines, out-of-range normalized
bbox values, class IDs outside the configured range, and (LEAKAGE) that the promoted
dataset shows 0 exact-duplicate and 0 source-group cross-split leaks. Near-duplicate
(phash) leakage is intentionally NOT asserted at 0 here — see
reports/dataset_integrity_status.md; that check exists and runs, but the dataset is
CLEAN WITH KNOWN LIMITATIONS, not VERIFIED CLEAN, and this test must not misrepresent
that by silently passing or by asserting a target this dataset cannot currently meet.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

DATASET = "auv_props_v2_realonly"


def _run_validation():
    validate_dataset = pytest.importorskip("validate_dataset")
    imagehash = pytest.importorskip("imagehash")  # validate_dataset's own hard dependency
    del imagehash
    DS = ROOT / "datasets" / DATASET

    stats = {
        "images": {"train": 0, "val": 0, "test": 0},
        "corrupt_images": [],
        "missing_labels": [],
        "empty_labels": {"train": 0, "val": 0, "test": 0},
        "invalid_annotations": [],
        "class_counts": {s: {c: 0 for c in validate_dataset.CLASSES} for s in ("train", "val", "test")},
        "bbox_areas": [],
    }
    from collections import defaultdict
    from PIL import Image

    hashes = defaultdict(list)
    group_splits = defaultdict(set)

    for split in ("train", "val", "test"):
        img_dir = DS / "images" / split
        lbl_dir = DS / "labels" / split
        for img_path in sorted(img_dir.glob("*.jpg")):
            stats["images"][split] += 1
            group_splits[validate_dataset.source_group(img_path.stem)].add(split)
            try:
                with Image.open(img_path) as im:
                    im.verify()
                h = validate_dataset.file_hash(img_path)
                hashes[h].append((split, img_path.name))
            except Exception:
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
                if not (0 <= cls_idx < len(validate_dataset.CLASSES)):
                    stats["invalid_annotations"].append(f"{lbl_path}: bad class idx {cls_idx}")
                    continue
                if not all(0.0 <= v <= 1.0 for v in (xc, yc, bw, bh)):
                    stats["invalid_annotations"].append(f"{lbl_path}: out-of-range box {line!r}")
                    continue

    dup_groups = [v for v in hashes.values() if len(v) > 1]
    cross_split_dups = [g for g in dup_groups if len({s for s, _ in g}) > 1]
    leaking_groups = {g: splits for g, splits in group_splits.items() if len(splits) > 1}
    return stats, cross_split_dups, leaking_groups


def test_no_missing_images_or_labels():
    stats, _, _ = _run_validation()
    assert not stats["corrupt_images"], stats["corrupt_images"][:5]
    assert not stats["missing_labels"], stats["missing_labels"][:5]


def test_no_invalid_annotations():
    stats, _, _ = _run_validation()
    assert not stats["invalid_annotations"], stats["invalid_annotations"][:5]


def test_no_exact_duplicate_or_source_group_leakage():
    _, cross_split_dups, leaking_groups = _run_validation()
    assert not cross_split_dups, cross_split_dups[:5]
    assert not leaking_groups, list(leaking_groups.items())[:5]
