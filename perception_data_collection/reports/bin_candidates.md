# Bins Candidates

`bins` is the production model's weakest class (test mAP50=0.019, see
`reports/bins_failure_diagnosis.md` at the repo root) — only 22 real instances exist in
the whole dataset, all from one video segment in `beaverauv_transdec`. Finding genuinely
new, independent real bins imagery was the top priority of this collection round.

## What was found

**1 frame machine-flagged `possible_bins`** by `filter_targets.py` (read-only
`models/best.pt` inference at `conf>=0.05`):

| Frame | Source | Detections | Assessment |
|-------|--------|------------|------------|
| `yt_mkRYTtIHUdo__seg0_0__856-890__f000720.jpg` | Ohio State vlog | `bins` 0.06, `torpedo_board` 0.074, both at the same tiny bbox (~100x40px) | **Visually inspected — false positive.** This frame is an outdoor interview shot (see `reports/video_candidates.md` post-download findings); the detection region has no real bin. Do not use. |

So the model-triage step found nothing trustworthy this round — expected, since
`models/best.pt` is the same weak-on-bins model that motivated this collection effort,
and only 220 frames were triaged in total.

## ★ HIGH VALUE — BINS (found by visual inspection, not the model)

Manually inspecting sampled frames (not flagged by the model at all, since the model
wasn't looking at the right sub-region) turned up a substantially better lead:

**`yt_Wn_xIXYw9B0_sec1__seg0_0__0-74__f000000.jpg`** (RoboSub 2026 Day 3 official
underwater feed, section 1) is a 6-tile camera grid mosaic where two tiles are
explicitly labeled **`A BINS`** and **`D BINS`**, each showing a real bins prop
underwater with a diver/tester present. This is a direct, confirmed sighting of new
bins imagery, independent of the existing 22-instance source (different event, different
year, different camera system — "provided in partnership with NIWC Pacific" per the
stream's title card).

**This is not yet a usable training frame** — it's a whole-frame broadcast composite
containing 6 tiles + text/logo overlays, and only ~1/6 of the frame area is the actual
bins content. Before this can enter annotation:

1. A human needs to identify the pixel region of the `A BINS`/`D BINS` tiles in this
   frame (and confirm the same crop region holds across nearby frames/timestamps, since
   the grid layout appeared consistent across the sampled frames from this source).
2. Re-sample frames from the source clip cropped to that region, at a higher rate than
   the 1-per-2s used here (the grid layout means most of each 2s-sampled frame is
   redundant broadcast furniture — worth resampling more densely once cropped to just
   the moving content).
3. Because this stream's tile arrangement and active/idle tiles change over time (the
   `yt_WVFAUVz8KUs_sec1` sample from the same broadcast format landed on an all-idle
   grid), a human should scrub more of `videos/raw/yt_Wn_xIXYw9B0_sec1.mp4` (and ideally
   download additional sections of the original 8-hour stream, since only 2 short
   sections were pulled here under the disk-budget constraint) to find more BINS-tile
   windows before committing to a crop-and-resample pass.

## General underwater frames (potential negative/background examples)

214 of 220 sampled frames were tagged `general_underwater` (no target-class detection
by the model, but the frame passed the underwater-segment filter). These are not bins
frames, but are listed here because a future dataset-balancing pass may want real
underwater negatives distinct from the existing sources — see
`manifests/frame_manifest.csv` for the full list, filterable by `filter_bucket`.

## Bottom line

Zero new bins training-ready frames were produced this round — but one strong, visually
confirmed lead (`yt_Wn_xIXYw9B0`'s BINS-labeled grid tiles) was found that the existing
model itself could not have surfaced (it never saw the right sub-region). Recommended
next action: a human manually reviews `videos/raw/yt_Wn_xIXYw9B0_sec1.mp4` and pulls
additional sections of the source livestream focused on `A BINS`/`D BINS` tile windows,
then crops before annotation. This is the single most actionable output of this
collection pass for the project's top priority.
