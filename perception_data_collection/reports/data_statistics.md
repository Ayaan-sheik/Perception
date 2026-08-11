# Data Statistics

All numbers below are measured from the actual files produced in this collection run
(`videos/raw/`, `videos/clips/`, `frames/`, `manifests/*.json`), not estimates.

## Videos

| Metric | Value |
|--------|------:|
| Distinct source videos researched (validated via `search_candidates.py`) | 8 |
| Downloaded files (long streams split into per-section files) | 12 |
| Videos/sections downloaded successfully | 12 / 12 |
| Total downloaded duration | 2697s (45.0 min) |
| Total downloaded size | 503 MB |
| Resolution cap | 720p |
| Sources with 0 underwater segments detected (correctly excluded) | 2 (Cornell 2017, KSU 2025) |

## Underwater segments / clips

| Metric | Value |
|--------|------:|
| Sources with >=1 underwater segment detected | 7 of 12 files (6 of 8 distinct videos) |
| Total underwater segment duration (from `detect_segments.py`) | ~1224s (~20.4 min) sampled at 1fps |
| Segments below the 30s clip floor (skipped, e.g. CMU tank) | 1 |
| Clips extracted (`extract_clips.py`) | 16 |
| Total clip duration | 1174.1s (19.6 min) |
| Clips size on disk | 185 MB |
| Distinct source videos represented in clips | 9 (file-level; parent videos: 6) |

## Frames

| Metric | Value |
|--------|------:|
| Frames sampled (1 per 2s, pre-dedup) | 649 |
| Frames kept after phash dedup (Hamming <=4) | 220 |
| Dedup rate | 66% dropped |
| Frames tagged `target_present` (gate/buoy/torpedo_board, model conf>=0.15) | 5 |
| Frames tagged `possible_bins` (model conf>=0.05) | 1 (visually confirmed **false positive** — see `bin_candidates.md`) |
| Frames tagged `general_underwater` (no model detection) | 214 |
| Frames rejected as blank/featureless | 0 |
| Frames in `frames/candidates/` (all triaged frames — everything passed the underwater filter) | 220 |
| Frames in `frames/rejected/` | 0 |

## Bins-specific

| Metric | Value |
|--------|------:|
| Model-flagged `possible_bins` frames | 1 (false positive on inspection) |
| Visually-confirmed new bins sightings (manual inspection, not model-flagged) | 1 frame region (`yt_Wn_xIXYw9B0_sec1`, grid tiles `A BINS`/`D BINS`) — not yet crop-extracted |
| New bins training-ready frames produced this round | 0 (requires a follow-up crop-and-resample pass, see `bin_candidates.md`) |

## Provenance

| Metric | Value |
|--------|------:|
| `manifests/clip_manifest.csv` rows | 16 |
| `manifests/frame_manifest.csv` rows | 220 |
| Distinct `source_id` values in frame manifest | 9 |
| Every frame traceable to a `youtube_url`? | Yes (via `metadata/<source_id>.json` -> `parent_youtube_url`) |

## Honest caveats

- The 3 official RoboNation streams are broadcast composites (PiP or 6-tile grid), not
  clean single-camera underwater footage — see `reports/video_candidates.md` "Post-download
  findings". Frame counts above include these composite frames as sampled; they are not
  yet crop-processed to isolate the underwater sub-region.
- Even-interval section selection on multi-hour streams (a necessity given the 20GB disk
  budget and no ability to watch 8 hours of video) landed on both active-run and idle
  moments — several sampled clips (`yt_Wn_xIXYw9B0_sec0`, `yt_WVFAUVz8KUs_sec0/sec1`)
  deduped down to just 1 frame each because the camera grid was static/idle for most of
  that particular 74s window. This is expected given the method, not a processing error.
