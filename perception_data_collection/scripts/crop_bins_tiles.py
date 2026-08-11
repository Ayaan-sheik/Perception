"""
Crops the A_BINS / D_BINS camera tiles out of the RoboSub 2026 broadcast grid mosaic
(source_id yt_Wn_xIXYw9B0_sec1) into standalone continuous video clips, preserving
original resolution within the tile (no upscaling/downscaling).

Background: yt_Wn_xIXYw9B0 ("RoboSub Underwater Livestream | Day 3", RoboNation) is a
6-camera broadcast grid, not a single clean underwater feed -- each tile is labeled by
course/task and the label ROTATES over the broadcast's timeline (the same physical tile
position showed "A GATE" in an earlier downloaded section of this same stream, and
"A BINS" in this section). The crop coordinates below are only valid for frames drawn
from this specific downloaded section (raw file yt_Wn_xIXYw9B0_sec1.mp4, corresponding
to original livestream timestamp *05:16:04-05:18:34), where visual inspection (contact
sheets of every sampled frame) confirmed the grid layout is stable and BINS-labeled
throughout.

Crop coordinates (1280x720 source frame, pixel rect [x1,y1,x2,y2)):
  A_BINS: (388, 403, 720, 637)   -> 332x234
  D_BINS: (748, 403, 1082, 637)  -> 334x234
Determined by rendering a calibration pixel-grid overlay on frame f000000 of this
section and visually reading tile boundaries against it (see conversation record /
reports/bins_review.md for the calibration image description).

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/crop_bins_tiles.py \
        --source-video perception_data_collection/videos/raw/yt_Wn_xIXYw9B0_sec1.mp4 \
        --out-dir perception_data_collection/videos/clips \
        --source-id yt_Wn_xIXYw9B0_sec1 \
        --max-duration-s 120
"""

import argparse
import json
import subprocess
from pathlib import Path

TILE_CROPS = {
    "A_BINS": (388, 403, 720, 637),
    "D_BINS": (748, 403, 1082, 637),
}


def crop_tile(source_video: Path, tile_name: str, rect: tuple, duration_s: float, out_path: Path) -> bool:
    x1, y1, x2, y2 = rect
    w, h = x2 - x1, y2 - y1
    cmd = [
        "ffmpeg", "-y", "-i", str(source_video), "-t", str(duration_s),
        "-vf", f"crop={w}:{h}:{x1}:{y1}",
        "-c:v", "libx264", "-preset", "veryfast",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc.returncode == 0 and out_path.exists()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-video", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--source-id", required=True)
    p.add_argument("--max-duration-s", type=float, default=120.0)
    args = p.parse_args()

    source_video = Path(args.source_video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for tile_name, rect in TILE_CROPS.items():
        out_name = f"{args.source_id}__{tile_name}_crop__0-{int(args.max_duration_s)}.mp4"
        out_path = out_dir / out_name
        ok = crop_tile(source_video, tile_name, rect, args.max_duration_s, out_path)
        print(f"{'OK  ' if ok else 'FAIL'} {out_name}  crop={rect}")
        if ok:
            results.append({
                "tile": tile_name, "source_id": args.source_id,
                "source_video": str(source_video), "crop_clip": str(out_path),
                "crop_rect_xyxy": list(rect), "duration_s": args.max_duration_s,
            })

    meta_path = out_dir.parent.parent / "metadata" / f"{args.source_id}_bins_tile_crops.json"
    meta_path.write_text(json.dumps(results, indent=2))
    print(f"{len(results)} tile crops written; metadata -> {meta_path}")


if __name__ == "__main__":
    main()
