# Bins Review — RoboSub 2026 Broadcast Grid Tile Extraction

> **Update (systematic full-stream search):** the sections below marked "Update" were
> added after a systematic coarse-to-fine search of the full ~8-hour Day 3 livestream
> and the full ~6h42m Day 2 livestream, replacing the earlier single-timestamp-guess
> approach. See "Systematic Search" section below for the method and full results.


Follow-up to the ★ HIGH VALUE — BINS lead identified in `bin_candidates.md`. This
report covers extracting the actual underwater bins camera tile out of the RoboSub
2026 broadcast grid mosaic and preparing it for human annotation. **Nothing here has
been added to `datasets/`, and nothing has been auto-labeled** — these are candidates
for human review only.

## Source

- **Video**: "RoboSub Underwater Livestream | Day 3", RoboNation
- **URL**: https://www.youtube.com/watch?v=Wn_xIXYw9B0
- **source_id**: `yt_Wn_xIXYw9B0_sec1` (one of two downloaded sections of this parent
  video; `parent_youtube_url` in `metadata/yt_Wn_xIXYw9B0_sec1.json` is the same for
  both sections — treat the whole parent video as ONE independent source for
  train/val/test purposes, see Leakage note below)
- **Downloaded section**: original livestream `*05:16:04-05:18:34` (150s), saved as
  `videos/raw/yt_Wn_xIXYw9B0_sec1.mp4`
- **Format**: this stream is a 6-camera broadcast grid mosaic (1280x720), not a single
  clean underwater feed — each tile is labeled by course/task, and the label rotates
  over the broadcast's timeline. An earlier downloaded section of this same parent
  video (`yt_Wn_xIXYw9B0_sec0`, timestamp `*01:12:56-01:15:26`) showed the identical
  tile grid *positions* labeled with GATE/OCTAGON tasks instead — confirming the crop
  coordinates below are only valid for frames drawn from this specific section/time
  window, not the whole parent video.

## Step 1 — Locating the tiles

Rendered a calibration pixel-grid overlay (100px red/green gridlines) on frame
`f000000` of this section and read tile boundaries directly against it. Both `A BINS`
and `D BINS` tiles are in the grid's bottom row (columns 2 and 3).

## Step 2 — Crop coordinates (1280x720 source frame, `[x1,y1,x2,y2)`)

| Tile | Crop rect | Size |
|------|-----------|------|
| `A_BINS` | (388, 403, 720, 637) | 332x234 |
| `D_BINS` | (748, 403, 1082, 637) | 334x234 |

Implemented in `scripts/crop_bins_tiles.py`. Cropped at original resolution (no
upscale/downscale).

## Step 3 — Layout stability

Checked by cropping these exact coordinates from every one of the 16 kept sampled
frames spanning the full 149s underwater segment previously detected in this section
(both halves, `seg0_0` 0-74.5s and `seg0_1` 74.5-149s) and visually comparing them as
contact sheets. **The grid layout is stable throughout this entire section** — same
tile positions, same labels (`A BINS`, `D BINS`) in every frame checked. One crop
config applies to the whole section; no layout changes to track.

## Step 4 — Continuous footage extracted

Cropped directly from the raw section video (not the already-split clips) to avoid a
seam, giving one continuous clip per tile:

| Clip | Source | Duration | Crop |
|------|--------|---------:|------|
| `videos/clips/yt_Wn_xIXYw9B0_sec1__A_BINS_crop__0-120.mp4` | `yt_Wn_xIXYw9B0_sec1.mp4` | 120s | A_BINS rect |
| `videos/clips/yt_Wn_xIXYw9B0_sec1__D_BINS_crop__0-120.mp4` | `yt_Wn_xIXYw9B0_sec1.mp4` | 120s | D_BINS rect |

(150s was available; capped at 120s per this project's clip-length policy.)

## Step 5 — Frame sampling

1 frame per 2s, phash-deduped (Hamming <=4), via the existing
`scripts/sample_and_dedupe_frames.py`. Every retained frame's full provenance
(source_id, original livestream timestamp, crop coordinates, frame-in-clip timestamp,
extracted clip, source URL) is in `manifests/bins_review_manifest.{csv,json}`.

## Step 6 — Review directory

```
frames/bins_review/
├── A_BINS/    6 frames (organized by source tile, not yet labeled)
├── D_BINS/   23 frames (22 from sec1 [no bin visible] + 1 from sec2 [new bin viewpoint,
             found via the systematic search below] — not yet labeled)
├── mixed/     empty — nothing straddled tiles or needed manual reclassification
└── rejected/  empty — no frame was corrupted/blank/unusable; all 29 are real,
               legible candidates (see honest content assessment below, and the
               systematic-search update, for which ones a human should actually
               keep vs discard)
```

## Step 7 — Per-group review

### `A_BINS/` (6 frames)

| | |
|---|---|
| Source video | `yt_Wn_xIXYw9B0_sec1.mp4` (RoboSub 2026 Day 3, RoboNation) |
| Timestamp range | 05:16:04.00 - 05:16:14.40 (original livestream) |
| Camera/tile | `A BINS` |
| Visual diversity | **Very low.** All 6 frames are the same static shot — a fixed
  underwater camera with no camera motion and no robot/diver interacting with the
  bins during this 10.4s window (only 6 of 60 sampled frames survived dedup because
  the shot is nearly motionless; content beyond this window wasn't captured since the
  downloaded section was limited to 150s by the disk-budget constraint from the
  original collection run). |
| Bins visible | **Yes — 6 of 6 frames (100%).** Two real bins props (crate/basket
  style) clearly visible, resting on the pool floor near lane-marker crosses. |
| Occlusion | None observed. |
| Distance/angle variation | None — single fixed viewpoint, same distance throughout. |
| Image quality | Good — sharp, well-lit, clean water, no motion blur. Crop resolution
  is only 332x234, noticeably lower detail than a full 1280x720 frame. |
| Useful for training? | **Yes, cautiously.** This is a genuine, independent (different
  event/year/pool/camera system) real bins sighting beyond the existing 22-instance
  baseline — valuable for that reason alone. But because all 6 frames are
  near-identical, they should be treated as roughly **one effective example**, not six
  independent ones, when a human balances the eventual training set (adding 6
  duplicate-looking crops of the same shot risks overweighting one viewpoint). |
| Useful for validation/test? | Possible as a single held-out example of "clean static
  bins, low resolution crop" if a future split wants that scenario represented, but low
  priority given how little independent signal 6 near-identical frames add. |

### `D_BINS/` (23 frames — 22 from `sec1`, no bin visible; 1 from `sec2`, new bin
viewpoint found by the systematic search, see the update section below)

| | |
|---|---|
| Source video | `yt_Wn_xIXYw9B0_sec1.mp4` (22 frames) + `yt_Wn_xIXYw9B0_sec2.mp4` (1 frame), both RoboSub 2026 Day 3, RoboNation |
| Timestamp range | 05:16:04.00 - 05:18:02.00 (`sec1`) and 06:40:00.00 (`sec2`) (original livestream) |
| Camera/tile | `D BINS` |
| Visual diversity | **Higher than A_BINS** — a diver descends and moves through frame,
  and what appears to be an AUV/ROV device is visible near the bottom-left of several
  later frames (from roughly `f004920` onward), giving real motion/pose variation. |
| Bins visible | **1 of 23 frames (the `sec2` frame at 06:40:00).** The 22 `sec1`
  frames (05:16:04-05:18:02) show no bins prop anywhere in this tile's field of view —
  a diver descends and a probable ROV moves through frame, but the bin itself is out
  of this camera's view during that window. The systematic search (below) found that
  the SAME tile position later shows a real, different-angle bin once the broadcast
  progresses — confirmed by downloading a new section at 06:40:00. **All of this was
  determined by direct visual inspection, not by trusting `models/best.pt`** (per the
  task's Step 8 instruction) — the model was not used to make this call at all. |
| Occlusion | N/A for the 22 no-bin frames. Not assessed as occluded/unoccluded for the
  1 new bin frame — single static shot, no occlusion observed. |
| Distance/angle variation | The `sec2` bin sighting is at a visibly different
  angle/distance/arrangement than the `A_BINS` sighting — genuine independent
  viewpoint diversity, not a duplicate. Diver/possible-ROV distance varies across the
  22 `sec1` frames (closer in later frames), but that's not bins-relevant. |
| Image quality | Good, comparable to A_BINS crop. |
| Useful for training? | The 22 `sec1` frames: **not as a bins-positive example** —
  no bin visible; potentially useful as a real-underwater hard-negative/background
  example if the project wants that category (human call, out of scope here). The 1
  `sec2` frame: **yes** — a second genuine, independent real bins sighting. |
| Useful for validation/test? | `sec1` frames: only useful for a negative/background
  role. The `sec2` bin frame: same caveat as `A_BINS` — one clean single-viewpoint
  example, low priority for a held-out split given how little independent signal one
  frame adds, but usable if needed. |

## Step 8 — Model-usage disclosure

`models/best.pt` was **not used at all** to decide whether these frames contain bins.
All bin-presence assessments above are from direct human (agent) visual inspection of
every retained frame, per the task's explicit instruction not to let the known-weak
detector filter out or validate bins content.

## Step 9 — Leakage protection

Every frame in this review, from both `A_BINS/` and `D_BINS/`, retains a `source_id`
and the same `parent_youtube_url` in `manifests/bins_review_manifest.json`. No frames
from either source have been assigned to train/val/test — that split decision is
explicitly deferred to a future dataset-builder step, which should treat each entire
parent video (all of `yt_Wn_xIXYw9B0`'s downloaded sections: `_sec0`, `_sec1`, `_sec2`)
as one indivisible source when assigning splits, consistent with this project's
existing per-source leakage-prevention convention.

---

## Systematic full-stream search (update)

The original review above was based on one manually-guessed 150s section. This update
replaces the guessing with a systematic coarse-to-fine search of the entire livestream,
per the follow-up task.

### Method

1. **Fast coarse probing, no download.** Built `scripts/probe_livestream.py`: resolve
   the signed direct CDN URL for a capped-resolution format ONCE via `yt-dlp -f ... -g`
   (no download), then reuse that URL for every probe with
   `ffmpeg -ss <t> -i <url> -frames:v 1` — a single-frame grab via fast approximate
   seek, no video encoding. ~6-8s per probe versus ~60s+ for downloading even a short
   clip per timestamp. Probe frames were written to a scratch directory outside
   `perception_data_collection/` (not permanently retained, per the task's instruction
   not to save all probe frames).
2. **Coarse pass**: every 10 minutes across the full duration of both streams —
   49 probes for Day 3 (`yt_Wn_xIXYw9B0`, 8:06:15), 41 probes for Day 2
   (`yt_WVFAUVz8KUs`, 6:42:01).
3. **Verification before reuse**: the known `A_BINS`/`D_BINS` crop coordinates were
   re-checked against a full-resolution frame from the newly-found window before
   cropping (not assumed) — confirmed identical tile *positions* in the grid; only the
   task-label/content of what's showing in each tile position changes over time.
4. **Fine inspection**: cropped the (scaled) `A_BINS`/`D_BINS` region from every coarse
   probe and visually inspected contact sheets to find exactly where the labeling
   changes and whether real bin content is present — not just whether the tile is
   labeled "BINS" (per the task's explicit warning not to assume the label implies a
   visible bin).
5. **Targeted download**: only after finding and visually confirming a promising new
   window was any real 720p section downloaded.

### Day 3 (`yt_Wn_xIXYw9B0`) results

- t=0 to t=18600 (0:00:00-5:10:00, ~31 probes): consistently `A_GATE`/`D_GATE`/
  `C2_OCTAGON` etc. — no BINS tiles.
- **t=19200 to t=27600 (5:20:00-7:40:00, ~2h20m): grid switches to
  `A_TORPEDOES`/`D_TORPEDOES`/`A_OCTAGON`/`D_OCTAGON`/`A_BINS`/`D_BINS`.** This matches
  and extends the originally-found window.
  - **`A_BINS` tile**: real bins visible throughout this entire ~2h20m span, but from
    a close inspection of 16 timestamps spread across the whole window, it is the
    **exact same static shot** the entire time — same camera, same bin position/
    orientation, no motion, no robot visible at any 10-min sample point. Downloading
    more of this window would not add real diversity; already fully captured by the
    original 150s section. **No new download needed or made for A_BINS.**
  - **`D_BINS` tile**: at the original 150s window (t=19200-19350ish, in `_sec1`), no
    bin was visible (diver + probable ROV only). Inspecting further points across the
    window found the picture **changes**: `D_BINS` shows no bin from t=19200 to
    t=22200, a stream glitch at t=22800, then from **t=23400 onward a real bin becomes
    visible, from a visibly different camera angle/distance/arrangement than
    `A_BINS`**, persisting through t=28200. **This is a genuinely independent second
    viewpoint**, not a duplicate — confirmed by downloading a new 120s section at
    t=24000 (`yt_Wn_xIXYw9B0_sec2`, section `*06:40:00-06:42:00`) and visually
    comparing the crop to the `A_BINS` crop side by side (different bin
    count/stacking, different pool background framing).
- t=28800 (8:00:00, final probe): grid tiles present but blank/idle — stream ending.

### Day 2 (`yt_WVFAUVz8KUs`) results — honest negative result

All 41 coarse probes (every 10 min, full 6h42m duration) were inspected:

- t=0 to t=13800 (0:00:00-3:50:00): consistently `A_GATE`/`D_GATE` — no BINS tiles.
- t=14400 to t=24000 (4:00:00-6:40:00, the remaining ~2h40m): grid tiles present but
  **blank/idle placeholder** at every single probe point — no live camera content at
  all, GATE or otherwise.

**No `A_BINS`/`D_BINS` (or any bins-labeled) tile was found anywhere in this stream.**
Unlike Day 3, this stream never appears to reach the torpedoes/octagon/bins phase of
the broadcast within the recorded archive — it goes from GATE tasks straight to an
idle/blank feed. **No section was downloaded from this source** — there was nothing to
download. (A finer probe of the exact t=13800-14400 transition boundary was not run;
this is a low-priority gap given the pattern strongly suggests the underwater cameras
were switched off, not that a brief BINS window was missed between 10-minute samples —
flagged here for transparency rather than silently omitted.)

### Deduplication / diversity accounting (honest, not inflated)

Per-tile raw vs. estimated visually-distinct clusters (phash Hamming distance <=8
greedy clustering across ALL retained frames for that tile, including across both Day 3
sections):

| Tile | Raw sampled | Kept after per-clip dedup | Estimated distinct visual clusters | Frames actually showing a bin |
|------|------------:|---------------------------:|------------------------------------:|-------------------------------:|
| `A_BINS` | 60 | 6 | 1 | 6 of 6 (100%) — but all 1 cluster |
| `D_BINS` | 120 (60+60) | 23 (22+1) | 10 | **1 of 23** (the single `sec2` frame) |

The 22 `D_BINS` frames from the first window form ~9 visually-distinct clusters of
diver/possible-ROV motion — real diversity, but **none of it is bins content**, so it
does not count toward the bins total. Only 2 frames across the entire search — one
from `A_BINS` (representing its 1 cluster) and one from `D_BINS`'s new window —
represent genuinely independent, visually-distinct bins sightings.

---

## Final output (updated)

```text
Source: RoboSub Underwater Livestream | Day 3 (RoboNation), https://www.youtube.com/watch?v=Wn_xIXYw9B0
Total stream duration searched: 8:06:15 (29175s), coarse-probed every 600s (49 points)
Time actually inspected via probes: 49 x ~1 frame (negligible download volume, no full download)
BINS windows found: 1 contiguous window, t=19200-27600 (~2h20m), grid-stable
Useful clips downloaded: 2 (yt_Wn_xIXYw9B0_sec1 150s [pre-existing], yt_Wn_xIXYw9B0_sec2 120s [new])
Raw candidate frames: 180 (60 A_BINS + 60 D_BINS[sec1] + 60 D_BINS[sec2])
Unique/diverse candidate frames: 29 kept after per-clip dedup; ~11 visually-distinct
  clusters total (1 A_BINS + 10 D_BINS, of which only 1 D_BINS cluster shows a bin)

A BINS:
  windows: 1 (t=19200-27600, sampled at t=19200 via sec1; rest of window confirmed
            identical by coarse inspection, not re-downloaded)
  useful clips: 1 (120s)
  unique bins examples: 1

D BINS:
  windows: 2 content-states in the same grid-position window — no bin (t=19200-22200)
            then a real, different bin (t=23400-27600+)
  useful clips: 2 (120s each: sec1 no-bin, sec2 new-bin-viewpoint)
  unique bins examples: 1 (from sec2; sec1 contributes 0 bins examples but ~9
            diver/motion clusters of possible non-bins value)

Second source: RoboSub Underwater Livestream | Day 2 (RoboNation), https://www.youtube.com/watch?v=WVFAUVz8KUs
  Total duration searched: 6:42:01 (24121s), coarse-probed every 600s (41 points)
  windows found: 0 — no BINS tile ever appears; GATE tasks then idle/blank feed
  useful clips: 0
  unique examples: 0
```

## Answers

1. **How many genuinely useful bins examples did we obtain?** **2 independent,
   visually-distinct bin sightings** across the whole systematic search (1 from
   `A_BINS`, 1 from `D_BINS`'s later window) — up from the 1 originally reported. Both
   are still essentially single-viewpoint/single-frame in character (their respective
   source windows are internally static).
2. **How visually diverse are they?** Still **low overall**, but improved: instead of
   one static viewpoint, there are now **two visually distinct camera angles/bin
   arrangements** of real bins props, from the same event/pool but different cameras.
   Within each viewpoint there is no distance/lighting/occlusion/approach variation —
   each is a single clean static shot.
3. **Are they sufficient to begin annotation?** Sufficient to annotate 2 independent
   examples. Still **not sufficient to meaningfully move the needle** on the bins
   class's near-total failure (mAP50=0.019) — 2 more real instances added to a base of
   22 is a ~9% increase in real bins instances, not a step-change.
4. **Should we search for more independent bins footage before annotation?** Yes.
   The systematic search materially improved the picture (1 -> 2 unique sightings) and
   confirmed a large, precisely-bounded active window (t=19200-27600 on Day 3) that
   was NOT exhaustively mined — only two 120s slices of a ~2h20m confirmed-active
   window were downloaded. Finer probing within that window (e.g. every 1-2 minutes,
   rather than 600s) would likely find brief moments of actual AUV-bin interaction
   (approach, occlusion) that 10-minute sampling is too coarse to catch reliably.
5. **Best next source to investigate after this one?** Still the same source, now with
   a precise target: finer-grained probing (1-2 min intervals) of
   `https://www.youtube.com/watch?v=Wn_xIXYw9B0` specifically within t=19200-27600,
   looking for moments of AUV/diver interaction with either bin (approach, occlusion,
   changing apparent distance) rather than more static reference shots. The Day 2
   stream (`yt_WVFAUVz8KUs`) is now a confirmed dead end for bins and should not be
   revisited unless a full (not archived-clip) version of that broadcast day becomes
   available elsewhere.

---

## CURRENT BINS DATA STATUS

**1. Still severely insufficient.**

Two additional independent real bins sightings were found and are worth keeping as
annotation candidates, but the total real-bins-instance count across the whole project
remains in the low tens (22 baseline + a small number of new instances from this
source), heavily concentrated in visually static, single-viewpoint shots. This is not
close to the volume or diversity (distance variation, occlusion, approach/departure,
lighting variety, multiple independent pools/events) needed to fix a class currently
failing at mAP50=0.019. Continued search — both finer probing of the already-confirmed
Day 3 window and entirely new sources — is recommended before or alongside annotation,
not instead of it; annotating what exists now is still worthwhile, but expectations for
its impact should be set conservatively.
