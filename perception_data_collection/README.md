# perception_data_collection

## 1. Why this directory exists

The AUV perception model (`models/best.pt`) is solid on `gate`, `buoy`, and
`torpedo_board`, but **`bins` is essentially non-functional (test mAP50=0.019)** — only
22 real `bins` instances exist in the entire production dataset, all from a single video
segment in one source (`datasets/raw/beaverauv_transdec`). See
`reports/bins_failure_diagnosis.md` at the repo root for the full diagnosis.

This directory finds, downloads, segments, and pre-triages *new* real underwater video
— prioritizing bins — into a review-ready candidate pool. It is a **data collection**
project, not part of the production perception pipeline: it does not train, evaluate,
or modify any existing model, dataset, or inference code.

## 2. What it contains

```
perception_data_collection/
├── scripts/     six pipeline stage scripts (search -> download -> segment -> clip ->
│                sample/dedupe -> filter), run in order against .venv-perception
├── videos/raw/  original downloaded videos (untouched after download)
├── videos/clips/  extracted 30s-2min continuous underwater clips
├── frames/sampled/    all deduped sampled frames, pre-filter (the full record)
├── frames/candidates/ frames the existing model flags as possibly useful (copies)
├── frames/rejected/   frames rejected as blank/featureless (copies)
├── metadata/    per-video/segment/clip JSON sidecars, full provenance
├── manifests/   clip_manifest.{csv,json}, frame_manifest.{csv,json} -- source_id-joined
└── reports/     video_candidates.md, bin_candidates.md, collection_report.md,
                 data_statistics.md
```

## 3. How to run the collection scripts

All scripts run under the repo's existing Phase 2 environment (`.venv-perception`),
which already has every dependency this pipeline needs (`ultralytics`, `opencv-python`,
`Pillow`, `ImageHash`). `yt-dlp` and `ffmpeg` are system binaries, already on `PATH`.

```bash
cd /home/ayaan/Desktop/Projects/AUV

# 1. Validate a hand/agent-researched candidate URL list (discovery itself is done via
#    WebSearch/WebFetch during an interactive research pass -- there is no YouTube API
#    key in this repo, so nothing here "searches YouTube" programmatically)
.venv-perception/bin/python perception_data_collection/scripts/search_candidates.py \
    --urls-file perception_data_collection/metadata/candidate_urls.txt

# 2. Download the approved subset (see metadata/download_plan.json)
.venv-perception/bin/python perception_data_collection/scripts/download_videos.py \
    --plan perception_data_collection/metadata/download_plan.json \
    --out-dir perception_data_collection/videos/raw \
    --meta-dir perception_data_collection/metadata

# 3. Detect underwater segments per downloaded video
.venv-perception/bin/python perception_data_collection/scripts/detect_segments.py \
    --video perception_data_collection/videos/raw/<source_id>.mp4 \
    --out perception_data_collection/metadata/<source_id>_segments.json

# 4. Extract 30s-2min clips from the detected segments
.venv-perception/bin/python perception_data_collection/scripts/extract_clips.py \
    --segments-json perception_data_collection/metadata/<source_id>_segments.json \
    --out-dir perception_data_collection/videos/clips \
    --source-id <source_id>

# 5. Sample + dedupe frames from each clip
.venv-perception/bin/python perception_data_collection/scripts/sample_and_dedupe_frames.py \
    --clip perception_data_collection/videos/clips/<clip_file>.mp4 \
    --out-dir perception_data_collection/frames/sampled

# 6. Triage frames with the existing (read-only) detector, bins-prioritized
.venv-perception/bin/python perception_data_collection/scripts/filter_targets.py \
    --frames-dir perception_data_collection/frames/sampled \
    --candidates-dir perception_data_collection/frames/candidates \
    --rejected-dir perception_data_collection/frames/rejected \
    --weights models/best.pt

# 7. Build provenance manifests
.venv-perception/bin/python perception_data_collection/scripts/build_manifest.py \
    --root perception_data_collection
```

## 4. Where downloaded videos go

`videos/raw/<source_id>.mp4` — original downloads, capped at 720p, sectioned (not full)
for the three multi-hour official livestream/feed sources given this machine's ~20GB
free-disk budget. Never modified after download. Gitignored (large, regeneratable from
`metadata/download_plan.json` + `search_candidates.py`/`download_videos.py`).

## 5. Where extracted clips go

`videos/clips/<source_id>__seg<N>_<chunk>__<start>-<end>.mp4` — 30s-2min continuous
underwater segments only, selected because `detect_segments.py` classified them as
underwater. Gitignored (large, regeneratable from `videos/raw/` + `metadata/*_segments.json`).

## 6. Where sampled frames go

`frames/sampled/` — every kept frame after phash dedup (the full untouched record).
`frames/candidates/` and `frames/rejected/` are **copies**, sorted by
`filter_targets.py`'s machine-suggested bucket — `frames/sampled/` is never itself
reorganized, so nothing is lost if the filtering thresholds are revisited later.
All three are gitignored.

## 7. How provenance is tracked

Every clip and frame is joined by a stable `source_id` (== one YouTube video) across
`metadata/<source_id>.json` (download provenance: URL, title, channel, license note,
timestamp) -> `metadata/<source_id>_segments.json` -> `metadata/<source_id>_clips.json`
-> `frames/sampled/*__sampling_log.json` -> `metadata/target_filter_results.json` ->
`manifests/clip_manifest.{csv,json}` and `manifests/frame_manifest.{csv,json}`. Nothing
in this collection stage assigns train/val/test splits — that groundwork (consistent
`source_id` tagging) exists specifically so a future dataset-assembly step can group by
source the same way `scripts/prepare_dataset.py` already does for the existing sources,
avoiding same-video-across-splits leakage (see
`reports/leakage_validation_auv_props_v2.md` for why this matters to this project).

## 8. How to review candidate frames

Open `frames/candidates/` and cross-reference `manifests/frame_manifest.csv` /
`metadata/target_filter_results.json` for each frame's suggested tag
(`target_present`, `possible_bins`, `general_underwater`) and raw detection
confidences. **Every tag here is a machine suggestion from a known-imperfect model
(`models/best.pt`, bins mAP50=0.019) — not a verified label.** `possible_bins` frames
are the highest priority to review first (`reports/bin_candidates.md` lists them).
Reject anything that isn't a genuine match to the project's actual bin definition;
do not assume a `possible_bins` tag is correct just because the model flagged it.

## 9. How this data eventually gets into the main dataset

This directory is a candidate pool, not a dataset. To use it: a human reviews
`frames/candidates/` (starting with `possible_bins`), manually labels the genuinely
useful frames (bounding boxes, correct class), and only then adds them as a new source
under `datasets/raw/`, to be merged in via `scripts/prepare_dataset.py` exactly like
the existing sources — including its per-source stratified splitting, so that
`source_id` groups from this collection never straddle train/val/test.

## 10. This is not the production perception pipeline

This directory does not modify, and must never modify, `datasets/`, `models/`,
`scripts/inference.py`, `ros2/`, or any other existing perception implementation.
Nothing here retrains, re-exports, or redeploys the model. `models/best.pt` is used
strictly read-only (`.predict()` only) in `filter_targets.py` for triage purposes.
