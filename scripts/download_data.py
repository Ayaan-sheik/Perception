"""
Phase 2 — pull real RoboSub-relevant datasets into datasets/raw/.

Two source types, handled differently:

1. GitHub-hosted, no-auth datasets (git clone). Currently: beaverauv/robosub_transdec_dataset
   (MIT licensed, real RoboSub competition photos: gate/buoy/bins/torpedo-board-era props).

2. Roboflow Universe datasets, which require a free Roboflow API key (bulk export is
   gated behind their API even for "open source" / CC BY 4.0 datasets). The key is read
   from the ROBOFLOW_API_KEY environment variable (see .env, gitignored) — never hardcode
   it in this file.

Run:
    .venv-perception/bin/python scripts/download_data.py --all
    .venv-perception/bin/python scripts/download_data.py --source beaverauv
    .venv-perception/bin/python scripts/download_data.py --source roboflow

Each dataset is written to datasets/raw/<name>/ with its own README/metadata describing
classes, image count, and license — see reports/dataset_report.md for the consolidated
version of this info.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

RAW_DIR = Path(__file__).resolve().parent.parent / "datasets" / "raw"

GITHUB_DATASETS = [
    {
        "name": "beaverauv_transdec",
        "url": "https://github.com/beaverauv/robosub_transdec_dataset.git",
        "license": "MIT",
        "note": "Real RoboSub competition-pool imagery (TRANSDEC facility), no auth required.",
    },
]

# (workspace, project, version) triples for Roboflow Universe. Version pinned explicitly
# so re-running this script later doesn't silently pull a different dataset revision.
ROBOFLOW_DATASETS = [
    {"workspace": "robocats-mcupa", "project": "robosub-2024", "version": 1,
     "note": "gate, bouy, channel, green_bouy, qual_gate, red_bouy, yellow_bouy"},
    {"workspace": "duke-robotics-club-2023", "project": "robosub-2023", "version": 1,
     "note": "gate + buoy glyphs, real + Unity-simulated images"},
    {"workspace": "robosub-2022", "project": "robosub-2022-dataset", "version": 1,
     "note": "gate + buoy variants"},
    {"workspace": "auv-project", "project": "underwater-gate-sample", "version": 1,
     "note": "gate only"},
]


def clone_github_datasets():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ds in GITHUB_DATASETS:
        dest = RAW_DIR / ds["name"]
        if dest.exists():
            print(f"[skip] {ds['name']} already present at {dest}")
            continue
        print(f"[clone] {ds['url']} -> {dest}")
        subprocess.run(["git", "clone", "--depth", "1", ds["url"], str(dest)], check=True)
        (dest / "SOURCE.json").write_text(json.dumps(ds, indent=2))


def download_roboflow_datasets():
    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("[skip] ROBOFLOW_API_KEY not set (see .env) — skipping Roboflow datasets.")
        return

    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for ds in ROBOFLOW_DATASETS:
        name = f"roboflow_{ds['workspace']}_{ds['project']}"
        dest = RAW_DIR / name
        if dest.exists():
            print(f"[skip] {name} already present at {dest}")
            continue
        try:
            project = rf.workspace(ds["workspace"]).project(ds["project"])
            version = project.version(ds["version"])
            print(f"[download] {ds['workspace']}/{ds['project']} v{ds['version']} -> {dest}")
            version.download("yolov11", location=str(dest))
            meta = {**ds, "roboflow_license": getattr(project, "license", "unknown")}
            (dest / "SOURCE.json").write_text(json.dumps(meta, indent=2))
        except Exception as e:
            print(f"[FAILED] {ds['workspace']}/{ds['project']}: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["beaverauv", "roboflow"], default=None)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

    if args.all or args.source == "beaverauv":
        clone_github_datasets()
    if args.all or args.source == "roboflow":
        download_roboflow_datasets()


if __name__ == "__main__":
    main()
