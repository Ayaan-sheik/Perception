"""Phase 2/3.5 — offline replay+detect+track evaluation, run directly against every video
frame (no ROS, no frame drops), matching scripts/eval_target_state.py's rationale. Reports
detection count, unique track-ID count, mean/median track length, and tracker-stage latency.

Optionally enables global motion compensation (GMC) via --gmc <method>, for the Task 3.5.15
before/after comparison against the same footage.

    .venv-perception/bin/python scripts/eval_tracking.py \
        --video videos/robosub_test_holdout.mp4 --weights models/best.pt --conf 0.1

    .venv-perception/bin/python scripts/eval_tracking.py \
        --video videos/robosub_test_holdout.mp4 --gmc sparse_lk
"""

import argparse
import statistics
import time
from collections import Counter

import cv2

from perception.detection.yolo_detector import YoloDetector
from perception.tracking.multi_object_tracker import MultiObjectTracker


def parse_args():
    p = argparse.ArgumentParser(description="Offline tracking evaluation on a real video.")
    p.add_argument("--video", required=True)
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--gmc", default=None, choices=[None, "sparse_lk", "orb", "ecc", "phase_corr"])
    return p.parse_args()


def main():
    args = parse_args()

    detector = YoloDetector(args.weights)
    tracker = MultiObjectTracker()

    motion_estimator = None
    if args.gmc is not None:
        from perception.tracking.motion import build_motion_estimator

        motion_estimator = build_motion_estimator(args.gmc)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {args.video!r}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    total_detections = 0
    track_frame_counts = Counter()
    tracker_latencies_ms = []
    gmc_latencies_ms = []
    gmc_valid_count = 0
    gmc_total_count = 0

    prev_gray = None
    frame_idx = 0
    timestamp = 0.0
    while frame_idx < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.predict(frame, conf=args.conf, imgsz=args.imgsz)
        total_detections += len(detections)

        global_motion = None
        if motion_estimator is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                t0 = time.perf_counter()
                global_motion = motion_estimator.estimate(prev_gray, gray, exclude_boxes=[d.bbox_xyxy for d in detections])
                gmc_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                gmc_total_count += 1
                if global_motion.valid:
                    gmc_valid_count += 1
            prev_gray = gray

        t0 = time.perf_counter()
        if motion_estimator is not None:
            tracks = tracker.update(detections, timestamp=timestamp, global_motion=global_motion)
        else:
            tracks = tracker.update(detections, timestamp=timestamp)
        tracker_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for t in tracks:
            track_frame_counts[t.track_id] += 1

        frame_idx += 1
        timestamp += 1.0 / native_fps

    cap.release()

    lengths = list(track_frame_counts.values())

    print(f"video: {args.video} ({frame_idx} frames processed, native_fps={native_fps:.2f})")
    print(f"gmc: {args.gmc}")
    print(f"{total_detections} detections")
    print(f"{len(track_frame_counts)} unique track IDs")
    if lengths:
        print(f"mean track length = {statistics.mean(lengths):.3f} frames")
        print(f"median track length = {statistics.median(lengths):.3f} frames")
        print(f"max track length = {max(lengths)} frames")
        print(f"tracks with length >= 5 frames: {sum(1 for l in lengths if l >= 5)}")

    if tracker_latencies_ms:
        s = sorted(tracker_latencies_ms)
        p95 = s[min(int(len(s) * 0.95), len(s) - 1)]
        print(f"tracker latency: mean {statistics.mean(tracker_latencies_ms):.4f} ms, p95 {p95:.4f} ms")

    if gmc_latencies_ms:
        s = sorted(gmc_latencies_ms)
        p95 = s[min(int(len(s) * 0.95), len(s) - 1)]
        print(f"gmc latency: mean {statistics.mean(gmc_latencies_ms):.4f} ms, p95 {p95:.4f} ms")
        print(f"gmc valid: {gmc_valid_count}/{gmc_total_count} ({gmc_valid_count / gmc_total_count:.1%})")


if __name__ == "__main__":
    main()
