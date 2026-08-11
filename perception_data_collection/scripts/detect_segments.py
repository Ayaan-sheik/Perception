"""
Detects continuous underwater segments within a raw downloaded video, using a cheap
CPU-only heuristic (no ML model — this stage runs before any object detector, and is
deliberately lightweight given this machine's shared-desktop RAM/GPU constraints).

Heuristic (documented explicitly, not a black box):
  1. Sample frames at ~1 fps via OpenCV.
  2. Per frame compute:
       blue_ratio = mean(B) / (mean(R) + mean(G) + mean(B) + eps)   [BGR channel means]
       brightness = mean(grayscale)
     Underwater footage skews blue/cyan (red light is absorbed first with depth);
     surface/deck/interview footage does not.
  3. Classify frame as "underwater" if blue_ratio > BLUE_RATIO_THRESH and
     DARK_FLOOR < brightness < BRIGHT_CEILING (rejects near-black lens-cap/transition
     frames and near-white overexposed surface glare).
  4. Reduce the per-second boolean sequence to contiguous runs, bridging gaps of
     <= MAX_GAP_S seconds of "not underwater" (a stray glare/blur frame, not a real cut).
  5. Keep runs with duration >= MIN_SEGMENT_S seconds.

Thresholds were calibrated by spot-checking frames from datasets/raw/beaverauv_transdec
(the one confirmed-real underwater source already in the repo) and this session's
downloaded RoboSub underwater-feed videos. These are heuristic defaults, not a trained
classifier — inspect metadata/<source_id>_segments.json output and adjust via CLI flags
if a source's water color/lighting differs enough to need retuning.

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/detect_segments.py \
        --video perception_data_collection/videos/raw/yt_j5FzyxXezUM.mp4 \
        --out perception_data_collection/metadata/yt_j5FzyxXezUM_segments.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

BLUE_RATIO_THRESH = 0.36
DARK_FLOOR = 15.0
BRIGHT_CEILING = 235.0
MAX_GAP_S = 3
MIN_SEGMENT_S = 25
SAMPLE_FPS = 1.0


def classify_frame(frame: np.ndarray) -> dict:
    b, g, r = frame[:, :, 0].mean(), frame[:, :, 1].mean(), frame[:, :, 2].mean()
    blue_ratio = b / (r + g + b + 1e-6)
    brightness = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
    is_underwater = (blue_ratio > BLUE_RATIO_THRESH) and (DARK_FLOOR < brightness < BRIGHT_CEILING)
    return {"blue_ratio": float(blue_ratio), "brightness": float(brightness), "is_underwater": bool(is_underwater)}


def sample_video(video_path: Path, sample_fps: float) -> list:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / sample_fps))

    samples = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            t = frame_idx / src_fps
            result = classify_frame(frame)
            result["t_s"] = t
            samples.append(result)
        frame_idx += 1
    cap.release()
    return samples


def samples_to_segments(samples: list) -> list:
    if not samples:
        return []
    runs = []
    cur_start = None
    cur_last_true_t = None
    gap_accum = 0.0
    prev_t = None

    for s in samples:
        if s["is_underwater"]:
            if cur_start is None:
                cur_start = s["t_s"]
            cur_last_true_t = s["t_s"]
            gap_accum = 0.0
        else:
            if cur_start is not None:
                gap = s["t_s"] - (prev_t if prev_t is not None else s["t_s"])
                gap_accum += gap
                if gap_accum > MAX_GAP_S:
                    runs.append((cur_start, cur_last_true_t))
                    cur_start = None
                    cur_last_true_t = None
                    gap_accum = 0.0
        prev_t = s["t_s"]

    if cur_start is not None:
        runs.append((cur_start, cur_last_true_t))

    segments = []
    for start, end in runs:
        duration = end - start
        if duration >= MIN_SEGMENT_S:
            in_run = [s for s in samples if start <= s["t_s"] <= end]
            segments.append({
                "start_s": round(start, 1),
                "end_s": round(end, 1),
                "duration_s": round(duration, 1),
                "mean_blue_ratio": round(float(np.mean([s["blue_ratio"] for s in in_run])), 4),
                "mean_brightness": round(float(np.mean([s["brightness"] for s in in_run])), 2),
                "n_samples": len(in_run),
            })
    return segments


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    video_path = Path(args.video)
    samples = sample_video(video_path, SAMPLE_FPS)
    segments = samples_to_segments(samples)

    out = {
        "source_video": str(video_path),
        "heuristic": "blue_channel_dominance_v1",
        "thresholds": {
            "blue_ratio_thresh": BLUE_RATIO_THRESH, "dark_floor": DARK_FLOOR,
            "bright_ceiling": BRIGHT_CEILING, "max_gap_s": MAX_GAP_S, "min_segment_s": MIN_SEGMENT_S,
        },
        "n_samples": len(samples),
        "segments": segments,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"{video_path.name}: {len(samples)} samples -> {len(segments)} underwater segments "
          f"(total {sum(s['duration_s'] for s in segments):.0f}s)")


if __name__ == "__main__":
    main()
