"""
Walks metadata/, videos/clips/, and frames/ to emit provenance manifests joined by
source_id: manifests/clip_manifest.{csv,json} and manifests/frame_manifest.{csv,json}.

Every row is traceable: source_id -> youtube_url (from metadata/<source_id>.json) ->
raw video -> segment -> clip (from metadata/<source_id>_clips.json) -> sampled frame
(from frames/sampled/*__sampling_log.json) -> filter bucket/tags (from
metadata/target_filter_results.json).

This is provenance only -- it does NOT assign train/val/test splits. It exists so a
future dataset-assembly step (analogous to scripts/prepare_dataset.py) can group by
source_id the same way the existing pipeline already does, to avoid the
same-video-across-splits leakage class of bug documented in
reports/leakage_validation_auv_props_v2.md.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/build_manifest.py \
        --root perception_data_collection
"""

import argparse
import csv
import json
from pathlib import Path


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    args = p.parse_args()

    root = Path(args.root)
    meta_dir = root / "metadata"
    manifests_dir = root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    video_meta = {}
    for f in meta_dir.glob("yt_*.json"):
        if f.name.endswith("_segments.json") or f.name.endswith("_clips.json"):
            continue
        d = load_json(f)
        if d and "source_id" in d:
            video_meta[d["source_id"]] = d

    clip_rows = []
    for f in meta_dir.glob("*_clips.json"):
        source_id = f.name.replace("_clips.json", "")
        clips = load_json(f, [])
        vmeta = video_meta.get(source_id, {})
        for c in clips:
            clip_rows.append({
                "source_id": source_id,
                "source_url": vmeta.get("youtube_url", ""),
                "source_title": vmeta.get("video_title", ""),
                "channel": vmeta.get("channel", ""),
                "raw_video_path": vmeta.get("downloaded_file", c.get("source_video", "")),
                "segment_idx": c["segment_idx"],
                "chunk_idx": c["chunk_idx"],
                "start_s": c["start_s"],
                "end_s": c["end_s"],
                "clip_path": c["clip_file"],
                "clip_duration_s": c["duration_s"],
            })

    filter_results = load_json(meta_dir / "target_filter_results.json", {"frames": []})
    filter_by_frame = {r["frame"]: r for r in filter_results.get("frames", [])}

    frame_rows = []
    for log_path in (root / "frames" / "sampled").glob("*__sampling_log.json"):
        log = load_json(log_path, {})
        clip_path = log.get("clip", "")
        clip_stem = Path(clip_path).stem
        source_id = clip_stem.split("__")[0] if clip_stem else ""
        for fr in log.get("frames", []):
            fr_result = filter_by_frame.get(fr["frame_path"], {})
            frame_rows.append({
                "source_id": source_id,
                "clip_path": clip_path,
                "frame_path": fr["frame_path"],
                "frame_timestamp_in_clip_s": fr["t_in_clip_s"],
                "phash": fr["phash"],
                "filter_bucket": fr_result.get("bucket", "unfiltered"),
                "suggested_tag": fr_result.get("tag", ""),
                "n_detections": len(fr_result.get("detections", [])),
            })

    # write CSV + JSON for both manifests
    if clip_rows:
        with open(manifests_dir / "clip_manifest.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(clip_rows[0].keys()))
            writer.writeheader()
            writer.writerows(clip_rows)
    (manifests_dir / "clip_manifest.json").write_text(json.dumps(clip_rows, indent=2))

    if frame_rows:
        with open(manifests_dir / "frame_manifest.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_rows)
    (manifests_dir / "frame_manifest.json").write_text(json.dumps(frame_rows, indent=2))

    print(f"clip_manifest: {len(clip_rows)} rows")
    print(f"frame_manifest: {len(frame_rows)} rows")
    print(f"distinct source_id count: {len(set(r['source_id'] for r in clip_rows))}")


if __name__ == "__main__":
    main()
