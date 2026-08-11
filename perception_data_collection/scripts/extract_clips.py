"""
Extracts 30s-2min clips from the underwater segments detected by detect_segments.py,
using ffmpeg (subprocess, stream copy where possible for speed).

Segments longer than 2 minutes are split into <=2min chunks so every output clip
respects the brief's 30s-2min target (bias toward 45-90s where a segment allows it).
Segments shorter than 30s (already filtered by detect_segments.py's 25s floor, but
double-checked here) are skipped.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/extract_clips.py \
        --segments-json perception_data_collection/metadata/yt_j5FzyxXezUM_segments.json \
        --out-dir perception_data_collection/videos/clips
"""

import argparse
import json
import subprocess
from pathlib import Path

MIN_CLIP_S = 30
MAX_CLIP_S = 120
TARGET_CLIP_S = 75  # bias split points toward 45-90s chunks


def chunk_segment(start: float, end: float) -> list:
    duration = end - start
    if duration < MIN_CLIP_S:
        return []
    if duration <= MAX_CLIP_S:
        return [(start, end)]
    n_chunks = max(1, round(duration / TARGET_CLIP_S))
    chunk_len = duration / n_chunks
    chunks = []
    for i in range(n_chunks):
        c_start = start + i * chunk_len
        c_end = min(end, c_start + chunk_len)
        if c_end - c_start >= MIN_CLIP_S:
            chunks.append((c_start, c_end))
    return chunks


def extract_clip(video_path: Path, start: float, end: float, out_path: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-ss", str(start), "-to", str(end), "-i", str(video_path),
        "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc.returncode == 0 and out_path.exists()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--segments-json", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--source-id", required=True)
    args = p.parse_args()

    data = json.loads(Path(args.segments_json).read_text())
    video_path = Path(data["source_video"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for seg_idx, seg in enumerate(data["segments"]):
        for chunk_idx, (c_start, c_end) in enumerate(chunk_segment(seg["start_s"], seg["end_s"])):
            clip_name = f"{args.source_id}__seg{seg_idx}_{chunk_idx}__{int(c_start)}-{int(c_end)}.mp4"
            out_path = out_dir / clip_name
            ok = extract_clip(video_path, c_start, c_end, out_path)
            print(f"{'OK  ' if ok else 'FAIL'} {clip_name} ({c_end - c_start:.0f}s)")
            if ok:
                written.append({
                    "clip_file": str(out_path), "source_id": args.source_id,
                    "source_video": str(video_path), "segment_idx": seg_idx,
                    "chunk_idx": chunk_idx, "start_s": round(c_start, 1), "end_s": round(c_end, 1),
                    "duration_s": round(c_end - c_start, 1),
                })

    manifest_path = out_dir.parent.parent / "metadata" / f"{args.source_id}_clips.json"
    manifest_path.write_text(json.dumps(written, indent=2))
    print(f"{args.source_id}: {len(written)} clips extracted")


if __name__ == "__main__":
    main()
