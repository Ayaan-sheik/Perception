"""
Validates a hand/agent-researched list of candidate video URLs.

This script does NOT discover videos — there is no YouTube Data API key in this repo's
.env (only ROBOFLOW_API_KEY, unrelated). Discovery happens via WebSearch/WebFetch during
an interactive research pass, and the resulting candidate table lives in
reports/video_candidates.md. This script's only job is to confirm each URL is still
public/downloadable right now and print authoritative title/duration/availability, using
`yt-dlp --simulate --skip-download` (no bytes downloaded).

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/search_candidates.py \
        --urls-file perception_data_collection/metadata/candidate_urls.txt
"""

import argparse
import subprocess
from pathlib import Path


def validate_url(url: str) -> dict:
    fmt = "%(title)s|||%(duration_string)s|||%(availability)s|||%(uploader)s|||%(upload_date)s"
    proc = subprocess.run(
        ["yt-dlp", "--simulate", "--skip-download", "--print", fmt, url],
        capture_output=True, text=True, timeout=60,
    )
    if proc.returncode != 0:
        return {"url": url, "ok": False, "error": proc.stderr.strip().splitlines()[-1] if proc.stderr else "unknown error"}
    line = proc.stdout.strip().splitlines()[-1]
    title, duration, availability, uploader, upload_date = line.split("|||")
    return {
        "url": url, "ok": True, "title": title, "duration": duration,
        "availability": availability, "uploader": uploader, "upload_date": upload_date,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urls-file", required=True, help="Text file, one candidate URL per line.")
    args = p.parse_args()

    urls = [l.strip() for l in Path(args.urls_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    for url in urls:
        result = validate_url(url)
        if result["ok"]:
            print(f"OK   {url}  |  {result['title']}  |  {result['duration']}  |  {result['availability']}  |  {result['uploader']}")
        else:
            print(f"SKIP {url}  |  {result['error']}")


if __name__ == "__main__":
    main()
