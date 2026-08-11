# Collection Report

## Goal

Find and prepare real-world underwater video to increase visual diversity for the AUV
perception detector, with priority on `bins` — the production model's weakest class
(test mAP50=0.019; only 22 real instances, all from one video segment). This is a
data-collection task only: no training, no changes to `datasets/`, `models/`,
`scripts/inference.py`, or `ros2/`.

## Methodology

1. **Discovery**: no YouTube Data API key exists in this repo, so discovery was done via
   WebSearch/WebFetch (interactive research), not a scripted API call. Query set covered
   RoboSub competition footage, AUV/ROV pool-test footage, and underwater livestream
   feeds — not just exact class names. 10 candidates were researched; 8 selected, 2
   (Bruin team "intro videos") explicitly skipped as heavily-edited marketing reels.
   Full table with scores and reasoning: `reports/video_candidates.md`.
2. **Validation**: every candidate URL confirmed public/downloadable via
   `yt-dlp --simulate --skip-download` (`scripts/search_candidates.py`) before scoring
   or downloading anything.
3. **Download**: `scripts/download_videos.py`, video-only (no audio needed), capped at
   720p, respecting a disk-space floor. The 3 multi-hour official RoboNation streams
   were pulled as bounded sections rather than in full, given ~20GB free disk on this
   machine. **One bug was hit and fixed during this run**: multiple
   `--download-sections` flags passed to a single yt-dlp invocation with one output
   filename silently overwrote all but the last section — caught by checking actual
   file durations against the plan, fixed by giving each section its own file/output
   template, and the affected videos were re-downloaded correctly (12 files, 45.0 min
   total, from the original 8 candidate videos). A second issue (a hung download when
   requesting an audio stream while seeking deep into a multi-hour livestream) was also
   hit and fixed by switching to video-only downloads, since audio isn't needed for
   frame extraction anyway.
4. **Underwater segment detection**: a documented heuristic (blue-channel dominance +
   brightness bounds, 1fps sampling, contiguous-run grouping with a 3s gap tolerance and
   25s minimum) in `scripts/detect_segments.py` — not a trained classifier. It correctly
   excluded 2 of 8 videos entirely (Cornell 2017, KSU 2025 — consistent with their lower
   speculative scores) and correctly found ~20 minutes of underwater content across the
   other 6. One known failure mode was observed and documented: it can be fooled by
   blue sky in outdoor shots (see the Ohio State vlog finding below).
5. **Clip extraction**: `scripts/extract_clips.py` (ffmpeg), 16 clips, 30s-2min each
   (bias toward ~75s), 1174s (19.6 min) total, from 9 file-level sources (6 distinct
   parent videos).
6. **Frame sampling + dedup**: `scripts/sample_and_dedupe_frames.py`, 1 frame per 2s,
   phash dedup (Hamming <=4). 649 raw samples -> 220 kept (66% dropped as
   near-duplicate) — explicitly optimized for visual diversity, not frame count.
7. **Target-presence triage**: `scripts/filter_targets.py`, loading `models/best.pt`
   **read-only** (`.predict()` only, mirroring `scripts/inference.py`'s pattern — never
   `.train()`/`.export()`). Recall-oriented thresholds (conf>=0.15 general,
   conf>=0.05 for bins specifically, given the model's known bins weakness). Every
   output is explicitly labeled a machine suggestion requiring human review, never a
   verified label.
8. **Provenance**: `scripts/build_manifest.py` joins every clip and frame back to a
   `source_id` and `youtube_url` via `metadata/*.json` sidecars, producing
   `manifests/clip_manifest.{csv,json}` and `manifests/frame_manifest.{csv,json}`.

## What was actually found

- **Best immediate-use clip**: `yt_FbCxjh5YnfE` (Palouse RoboSub Club pool test) —
  genuinely clean, full-frame, single-camera underwater footage of a real small AUV.
  No further processing needed before annotation.
- **Most important discovery for the bins priority**: the RoboSub 2026 official
  underwater feed (`yt_Wn_xIXYw9B0`) is a 6-camera broadcast grid with tiles explicitly
  labeled by task — one sampled frame shows tiles labeled `A BINS` and `D BINS` with
  real bins props visible underwater. This is a confirmed, independent new bins sighting
  that the existing weak model could not have found on its own (see
  `reports/bin_candidates.md`). It is not yet a usable training frame — it needs a
  human to identify the tile crop region and a follow-up cropped re-sampling pass.
- **Model triage found nothing directly usable this round**: only 1 frame was
  model-flagged `possible_bins`, and visual inspection confirmed it as a false positive
  (an unrelated interview-shot frame). This is an honest negative result, not glossed
  over — it reflects that `models/best.pt` is exactly the model whose bins weakness
  motivated this whole effort, so it's unsurprising it also can't reliably spot bins in
  new footage without a human in the loop.
- **Heuristic limitation observed and documented**: the underwater-segment detector
  was fooled by blue sky in one interview-format video (Ohio State vlog), flagging a
  34s "underwater" segment that is actually an outdoor shot. Documented in
  `scripts/detect_segments.py` and `reports/video_candidates.md` rather than silently
  including it as real data.
- **2 of 8 candidates correctly excluded**: Cornell 2017 and KSU 2025 submission videos
  produced 0 underwater segments — the heuristic did not force inclusion of footage that
  wasn't genuinely underwater.

## Statistics

See `reports/data_statistics.md` for the full numeric breakdown.

## Next steps (human review required before any of this enters training)

1. Review `frames/candidates/` (220 frames, all currently in one bucket since nothing
   was rejected as blank) via `manifests/frame_manifest.csv`.
2. Priority: manually scrub `videos/raw/yt_Wn_xIXYw9B0_sec1.mp4` and ideally download
   additional sections of the source 8-hour livestream to find more `A BINS`/`D BINS`
   grid-tile windows, then crop and re-sample at higher density — this is the most
   promising lead for the project's top-priority class.
3. For the Palouse clip, human annotation (bounding boxes) can proceed directly — it's
   already a clean, usable source.
4. Discard the Ohio State vlog's one flagged clip (confirmed heuristic false positive).
5. Once labeled, new sources get added under `datasets/raw/` and merged via the
   existing `scripts/prepare_dataset.py`, grouping by `parent_youtube_url` (recorded in
   every `metadata/*.json`) to keep sections of the same source video out of different
   train/val/test splits — consistent with this project's existing leakage-prevention
   convention (`reports/leakage_validation_auv_props_v2.md`).

## What was NOT done (explicitly out of scope for this task)

- No training, evaluation, or export of any model.
- No modification of `datasets/`, `models/`, `scripts/inference.py`, `ros2/`, or any
  other existing perception implementation.
- No automatic cropping of the broadcast composite frames — flagged as necessary
  follow-up work for a human, not attempted here given the risk of introducing
  incorrect crops without careful, unhurried geometry work.
- No frames were added to any training/validation/test dataset. Everything produced by
  this task stops at `perception_data_collection/frames/candidates/`, at the explicit
  human-review boundary the brief specifies.
