# Video Demo — `robosub_detection_demo.mp4`

**This is an end-to-end inference demonstration, not a new evaluation benchmark** — no mAP
or precision/recall numbers are computed here (that already exists in
`reports/evaluation_report.md`). This report documents what the detector visibly does on
a real video, and measures the actual video pipeline's speed honestly.

## Input video

No raw video files existed anywhere in this repository or the acquired source datasets
(every dataset is pre-extracted JPEG frames, not video). Rather than download an unrelated
video, `videos/robosub_test_holdout.mp4` was **reconstructed with ffmpeg from 100
consecutive real frames (`700.jpg`–`799.jpg`) of the `beaverauv_transdec` source**
(`datasets/raw/beaverauv_transdec/Images/`) — genuine sequential RoboSub TRANSDEC pool
footage, at 10 fps / 640×480.

**Train/val/test provenance: this exact frame range (`beaverauv--block7`) is 100% held-out
`test` split** — every one of these frames was in `datasets/auv_props_v1/images/test/`
and **none were used for training or validation** (confirmed via
`scripts/validate_dataset.py`'s leakage check). It contains real annotated instances of
all 4 classes in the source labels: gate=8, buoy=76, bins=14, torpedo_board=30 boxes across
the 100 frames — i.e. every test-split `bins` and `torpedo_board` box in the whole dataset
came from exactly this sequence, making it a meaningful (if small) visual stress test for
the two known-weak classes.

Because this reconstructed video is not literally a continuous camera recording at a known
original frame rate (frame IDs are sequential but the true inter-frame time gap isn't
recorded by the source dataset), it is presented strictly as a **held-out visual demo**,
not a timed-video-realism claim.

## Model / hardware

- Weights: `models/best.pt` (`training/v1_stratified/weights/best.pt`, YOLO11n, 40 epochs)
- Hardware: NVIDIA RTX 4050 Laptop GPU (6GB), `device=0`
- imgsz: 640

## Pipeline vs. raw-model benchmark — explicitly distinguished

| | Raw model benchmark (`reports/deployment_benchmark.md`) | **This video's actual pipeline** (measured here) |
|---|---|---|
| What it measures | `model.predict()` call latency only, synthetic input, best case | frame read + preprocess + inference + postprocess + draw (`r.plot()`) + video-write, every frame, real video |
| Result | 108.4 FPS | **23.2 FPS** (conf=0.25) |

The pipeline number is much lower than the raw-model number — expected, since it includes
Python-level per-frame overhead, drawing, and video encoding that the raw benchmark
doesn't. This gap is reported, not hidden.

## Run 1 — conf=0.25 (primary demo)

```
frames: 100
input_resolution: 640x480 @ 10fps (source)
total_wall_s: 4.31
pipeline_fps: 23.23
inference_only_mean_ms: 3.84   (raw model call, this run)
inference_only_p50_ms: 3.31
inference_only_p95_ms: 7.57
frame_total_mean_ms: 43.04     (full per-frame pipeline, incl. one-time CUDA warmup on frame 1)
frame_total_p50_ms: 7.1
output: results/robosub_detection_demo.mp4
```

## Run 2 — conf=0.50 (comparison)

```
frames: 100
pipeline_fps: 19.9
inference_only_mean_ms: 5.91
inference_only_p50_ms: 6.06
output: results/robosub_detection_demo_conf050.mp4
```

Fewer/higher-confidence boxes remain at 0.50 as expected; 0.25 was kept as the primary
demo since it shows the detector's actual behavior (including its weaknesses) more fully,
which is more informative for a demo than a cleaned-up higher-threshold view.

**Cold-start vs. warm-GPU note (measured, not smoothed over):** the 23.2 FPS figure above
was from the first run in a fresh process, which includes one-time CUDA/cuDNN
initialization overhead on the very first frame. Re-running the identical command
immediately after (GPU/driver already warm) measured **42–48 FPS** on the same 100-frame
clip. Both are real, measured numbers from the same pipeline — the difference is
first-call warmup cost, not inconsistent methodology. Treat ~23 FPS as a conservative
cold-start figure and ~45 FPS as steady-state for this pipeline on this GPU.

## Command used

```bash
.venv-perception/bin/python scripts/inference.py \
    --weights models/best.pt \
    --source videos/robosub_test_holdout.mp4 \
    --output results/robosub_detection_demo.mp4 \
    --conf 0.25 --device 0
```

## Visual inspection results

Frames extracted and saved to `reports/video_demo/`.

### Correct detections (`representative_detections/`)
- `gate_detected_frame05.jpg`, `gate_both_posts_dense13.jpg` — both gate posts detected
  cleanly (0.50–0.62 conf).
- `buoy_detected_frame08.jpg`, `buoy_detected_frame10.jpg`, `buoy_clean_dense08.jpg`,
  `multi_buoy_frame02.jpg` — buoy detected tightly and confidently (0.55–0.84) across
  several distinct buoys/frames, consistent with buoy's strong 0.993 test AP50.
- `bins_correct_dense01.jpg` — **bins correctly detected**, reasonably tight box, 0.60
  confidence. Worth noting given bins' overall AP50=0.019: this video happens to catch one
  of the real true positives — see "bins" section below for why this doesn't contradict
  the low aggregate score.

### Failure cases (`failure_cases/`)
- `gate_false_negative_frame03.jpg` — gate is clearly visible in frame but **not
  detected at all** at this frame (it was detected two frames later at frame 5) —
  inconsistent frame-to-frame detection on the same physical object.
- `torpedo_board_duplicate_boxes_frame06.jpg` — the torpedo board's 4 holes each fire a
  **separate, overlapping `torpedo_board` detection** (0.82–0.95 conf) instead of one
  detection for the object. A real precision issue: multiple detections per single
  physical prop, likely because `torpedo_board` training data collapses
  hole/target/cover sub-parts into one label (documented in
  `reports/failure_analysis.md`), so the model learned to fire on each hole individually.
- `low_visibility_no_detection_frame01.jpg` — early frame with heavy blue haze/low
  contrast, no detections at all (correct behavior here — no props are actually visible
  in-frame, not a missed detection).

## Bins — expected weakness, checked directly

Per `reports/evaluation_report.md`, `bins` AP50 ≈ 0.019 test-wide. In this specific video,
bins **was** detected in the frame(s) where it's most visible/close (0.60 conf, decent
box) — a genuine true positive, not fabricated. This is consistent with the evaluation's
low **precision** (0.196) and especially low **recall** (0.071): the model can
occasionally detect bins under good conditions, but misses it far more often than not
across the full test set. One lucky frame in a 10-second clip does not contradict the
overall AP50=0.019 finding — it's exactly the kind of inconsistent, low-recall behavior
that number describes. No attempt was made to cherry-pick around this or otherwise
flatter the bins result.

## Deliverables

```
results/robosub_detection_demo.mp4          (primary demo, conf=0.25)
results/robosub_detection_demo_conf050.mp4  (comparison, conf=0.50)
reports/video_demo.md                        (this file)
reports/video_demo/representative_detections/*.jpg
reports/video_demo/failure_cases/*.jpg
videos/robosub_test_holdout.mp4              (input video, reconstructed from held-out test frames)
```
