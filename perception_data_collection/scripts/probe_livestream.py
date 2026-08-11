"""
Coarse-probes a long YouTube livestream at regular timestamp intervals, extracting one
low-resolution frame per probe point WITHOUT downloading the stream -- used to locate
promising windows (e.g. where a broadcast grid shows a BINS-labeled tile) before
committing to a real, disk-budgeted --download-sections pull.

Efficiency: yt-dlp is invoked ONCE per run (`-g`, get-url) to resolve the signed direct
CDN URL for a capped-resolution format; every subsequent probe reuses that same URL
with `ffmpeg -ss <t> -i <url> -frames:v 1` (fast approximate seek + single-frame
extract, no video encoding) rather than re-invoking yt-dlp per probe. This is roughly
an order of magnitude cheaper per probe than downloading a short clip per timestamp.
The signed URL is time-limited (~6h) but that comfortably covers one probing session.

Probe frames are written to a directory intended to be temporary/scratch (this script
does not enforce that -- pass a path outside perception_data_collection/ for anything
you don't want to keep, per project convention of not permanently storing raw probe
frames).

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/probe_livestream.py \
        --url https://www.youtube.com/watch?v=Wn_xIXYw9B0 \
        --interval-s 600 --start-s 0 --end-s 29175 --height 480 \
        --out-dir /tmp/probe_scratch/wn_xixyw9b0
"""

import argparse
import subprocess
from pathlib import Path


def get_direct_url(url: str, height: int) -> str:
    proc = subprocess.run(
        ["yt-dlp", "-f", f"bestvideo[height<={height}]", "-g", url],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp -g failed: {proc.stderr.strip()}")
    return proc.stdout.strip().splitlines()[0]


def probe_frame(direct_url: str, timestamp_s: float, out_path: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-ss", str(timestamp_s), "-i", direct_url,
        "-frames:v", "1", "-q:v", "5", "-update", "1", str(out_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        return False  # deep-seek stalls happen occasionally; skip and move on rather than crash the whole probe run
    return proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--interval-s", type=float, required=True)
    p.add_argument("--start-s", type=float, default=0)
    p.add_argument("--end-s", type=float, required=True)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    direct_url = get_direct_url(args.url, args.height)
    print(f"resolved direct URL (height<={args.height})")

    t = args.start_s
    n_ok, n_fail = 0, 0
    while t <= args.end_s:
        out_path = out_dir / f"t{int(t):06d}.jpg"
        ok = probe_frame(direct_url, t, out_path)
        h, rem = divmod(t, 3600)
        m, s = divmod(rem, 60)
        print(f"{'OK  ' if ok else 'FAIL'} t={int(t):06d}s ({int(h):02d}:{int(m):02d}:{int(s):02d})")
        n_ok += ok
        n_fail += not ok
        t += args.interval_s

    print(f"\n{n_ok} probes ok, {n_fail} failed, written to {out_dir}")


if __name__ == "__main__":
    main()
