"""
Builds the provenance manifest for perception_data_collection/frames/bins_review/ —
every frame extracted from any A_BINS / D_BINS broadcast-grid tile crop, across all
downloaded sections (matched by metadata/<source_id>_bins_tile_crops.json), with
absolute original-livestream timestamps computed from each section's known offset (so
a human reviewer can jump straight to the right moment in the original YouTube video,
not just the locally re-encoded/cropped clip). Frames are matched back to the section
that produced their crop clip via the clip filename's source_id prefix, so results from
multiple sections of the same or different parent videos are all included correctly.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/build_bins_review_manifest.py \
        --root perception_data_collection
"""

import argparse
import csv
import json
from pathlib import Path


def parse_section_start(section_str: str) -> float:
    """'*05:16:04-05:18:34' -> 19164.0 (seconds into the original livestream)."""
    start = section_str.lstrip("*").split("-")[0]
    h, m, s = (int(x) for x in start.split(":"))
    return h * 3600 + m * 60 + s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    meta_dir = root / "metadata"

    # discover every section that had bins tiles cropped
    sections = {}  # source_id -> (source_meta, crop_by_tile)
    for crops_file in meta_dir.glob("*_bins_tile_crops.json"):
        source_id = crops_file.name.replace("_bins_tile_crops.json", "")
        source_meta = json.loads((meta_dir / f"{source_id}.json").read_text())
        tile_crops = json.loads(crops_file.read_text())
        sections[source_id] = (source_meta, {c["tile"]: c for c in tile_crops})

    rows = []
    for tile_name in ("A_BINS", "D_BINS"):
        log_files = sorted((root / "frames" / "bins_review" / tile_name).glob("*__sampling_log.json"))
        for log_file in log_files:
            log = json.loads(log_file.read_text())
            # crop clip filename: "<source_id>__<TILE>_crop__<start>-<end>.mp4"
            clip_stem = Path(log["clip"]).stem
            source_id = clip_stem.split(f"__{tile_name}_crop")[0]
            source_meta, crop_by_tile = sections[source_id]
            section_start_s = parse_section_start(source_meta["section_downloaded"])
            crop = crop_by_tile[tile_name]
            for fr in log["frames"]:
                original_stream_s = section_start_s + fr["t_in_clip_s"]
                h, rem = divmod(original_stream_s, 3600)
                m, s = divmod(rem, 60)
                rows.append({
                    "tile": tile_name,
                    "source_id": source_id,
                    "parent_youtube_url": source_meta["parent_youtube_url"],
                    "source_url": source_meta["youtube_url"],
                    "video_title": source_meta["video_title"],
                    "crop_rect_xyxy": crop["crop_rect_xyxy"],
                    "crop_clip": crop["crop_clip"],
                    "frame_path": fr["frame_path"],
                    "t_in_crop_clip_s": fr["t_in_clip_s"],
                    "original_livestream_timestamp_s": round(original_stream_s, 1),
                    "original_livestream_timestamp_hms": f"{int(h):02d}:{int(m):02d}:{s:05.2f}",
                    "phash": fr["phash"],
                })

    manifests_dir = root / "manifests"
    with open(manifests_dir / "bins_review_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            r2 = dict(r)
            r2["crop_rect_xyxy"] = str(r2["crop_rect_xyxy"])
            writer.writerow(r2)
    (manifests_dir / "bins_review_manifest.json").write_text(json.dumps(rows, indent=2))

    print(f"{len(rows)} bins_review frames written to manifests/bins_review_manifest.{{csv,json}}")
    for tile in ("A_BINS", "D_BINS"):
        n = sum(1 for r in rows if r["tile"] == tile)
        print(f"  {tile}: {n} frames")


if __name__ == "__main__":
    main()
