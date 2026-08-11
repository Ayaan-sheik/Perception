"""
Samples frames from an extracted clip at a configurable interval (default 1 frame per
2 seconds) and drops near-duplicate frames using perceptual hashing (phash), so the
output is visually diverse rather than maximally large.

Dedup threshold reuses this repo's existing near-duplicate convention (phash + Hamming
distance) established in reports/leakage_validation_auv_props_v2.md, which uses
distance <= 6 for cross-source near-duplicate detection. For pure intra-clip temporal
dedup (consecutive sampled frames of the same continuous shot) a tighter threshold is
more appropriate — DEDUP_HAMMING_THRESH=4 is the default here; frames within this
distance of the most recently *kept* frame (sliding comparison, not global O(n^2)) are
dropped as redundant.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/sample_and_dedupe_frames.py \
        --clip perception_data_collection/videos/clips/yt_j5FzyxXezUM__seg0_0__2443-2503.mp4 \
        --out-dir perception_data_collection/frames/sampled \
        --sample-interval-s 2.0
"""

import argparse
import json
from pathlib import Path

import cv2
import imagehash
from PIL import Image

DEDUP_HAMMING_THRESH = 4


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clip", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sample-interval-s", type=float, default=2.0)
    args = p.parse_args()

    clip_path = Path(args.clip)
    clip_stem = clip_path.stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * args.sample_interval_s))

    kept = []
    last_hash = None
    frame_idx = 0
    sampled_count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            sampled_count += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            h = imagehash.phash(pil_img)
            is_dup = last_hash is not None and (h - last_hash) <= DEDUP_HAMMING_THRESH
            if not is_dup:
                t_s = frame_idx / fps
                frame_name = f"{clip_stem}__f{frame_idx:06d}.jpg"
                out_path = out_dir / frame_name
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                kept.append({
                    "frame_path": str(out_path), "clip_path": str(clip_path),
                    "frame_idx": frame_idx, "t_in_clip_s": round(t_s, 2), "phash": str(h),
                })
                last_hash = h
        frame_idx += 1
    cap.release()

    log_path = out_dir / f"{clip_stem}__sampling_log.json"
    log_path.write_text(json.dumps({
        "clip": str(clip_path), "sample_interval_s": args.sample_interval_s,
        "dedup_hamming_thresh": DEDUP_HAMMING_THRESH, "n_sampled": sampled_count,
        "n_kept": len(kept), "frames": kept,
    }, indent=2))
    print(f"{clip_stem}: sampled {sampled_count}, kept {len(kept)} after dedup (dropped {sampled_count - len(kept)})")


if __name__ == "__main__":
    main()
