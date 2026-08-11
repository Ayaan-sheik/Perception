"""
Downloads the approved candidate videos listed in metadata/download_plan.json into
videos/raw/, using yt-dlp. Writes a paired metadata/<source_id>.json sidecar per video
recording full provenance (source URL, title, channel, license note, resolution,
sections downloaded, download timestamp).

Resolution is capped at 720p and, for long official livestream/feed videos, only a few
bounded time sections are pulled (via yt-dlp --download-sections) rather than the full
multi-hour file, to respect this machine's disk budget (~20GB free at plan time). Before
each download a free-disk-space floor is enforced.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/download_videos.py \
        --plan perception_data_collection/metadata/download_plan.json \
        --out-dir perception_data_collection/videos/raw \
        --meta-dir perception_data_collection/metadata
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


def download_one_file(file_id: str, url: str, section: str, out_dir: Path, meta_dir: Path,
                       min_free_gb: float, entry: dict) -> dict:
    """Downloads a single output file for one file_id. `section` is a yt-dlp
    --download-sections spec, or None for a full-video download. Each (parent video,
    section) pair gets its own file_id and output file -- passing multiple
    --download-sections to a single yt-dlp invocation with one output template was
    found to silently overwrite all but the last section (same filename each time), so
    each section here is a separate subprocess call with a distinct file_id/filename."""
    existing = sorted(out_dir.glob(f"{file_id}.*"))
    if existing and (meta_dir / f"{file_id}.json").exists():
        return {"source_id": file_id, "status": "skipped", "reason": "already downloaded"}

    avail = free_gb(out_dir)
    if avail < min_free_gb:
        return {"source_id": file_id, "status": "skipped", "reason": f"only {avail:.1f}GB free, floor is {min_free_gb}GB"}

    out_template = str(out_dir / f"{file_id}.%(ext)s")
    # Video-only: audio isn't needed for frame extraction, and requesting an audio
    # stream while seeking deep into a multi-hour livestream (--download-sections)
    # was observed to hang indefinitely on this network (audio input failed to open,
    # no retry/backoff) -- video-only sidesteps that entirely and downloads faster.
    cmd = ["yt-dlp", "-f", "bestvideo[height<=720]", "-o", out_template]
    if section:
        cmd += ["--download-sections", section, "--force-keyframes-at-cuts"]
    cmd.append(url)

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0:
        return {"source_id": file_id, "status": "failed", "reason": proc.stderr.strip().splitlines()[-1] if proc.stderr else "yt-dlp error"}

    downloaded = sorted(out_dir.glob(f"{file_id}.*"))
    if not downloaded:
        return {"source_id": file_id, "status": "failed", "reason": "yt-dlp reported success but no output file found"}
    downloaded_file = downloaded[0]

    sidecar = {
        "source_id": file_id,
        "parent_youtube_url": url,  # group by THIS field (not source_id) to keep sections
                                     # of the same source video out of different train/val/test splits
        "youtube_url": url,
        "video_title": entry["title"],
        "channel": entry["channel"],
        "upload_date": entry.get("upload_date"),
        "downloaded_file": str(downloaded_file),
        "section_downloaded": section,
        "reason": entry.get("reason"),
        "resolution_cap": "720p",
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "file_size_bytes": downloaded_file.stat().st_size,
    }
    (meta_dir / f"{file_id}.json").write_text(json.dumps(sidecar, indent=2))
    return {"source_id": file_id, "status": "ok", "file": str(downloaded_file), "size_mb": round(sidecar["file_size_bytes"] / 1e6, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--meta-dir", required=True)
    args = p.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    out_dir = Path(args.out_dir)
    meta_dir = Path(args.meta_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    min_free_gb = plan.get("min_free_gb_floor", 5)

    results = []
    for entry in plan["videos"]:
        sections = entry.get("sections")
        if sections:
            for i, section in enumerate(sections):
                file_id = f"{entry['source_id']}_sec{i}"
                result = download_one_file(file_id, entry["url"], section, out_dir, meta_dir, min_free_gb, entry)
                results.append(result)
                print(result)
        else:
            result = download_one_file(entry["source_id"], entry["url"], None, out_dir, meta_dir, min_free_gb, entry)
            results.append(result)
            print(result)

    ok = sum(1 for r in results if r["status"] == "ok")
    print(f"\n{ok}/{len(results)} files downloaded successfully.")


if __name__ == "__main__":
    main()
