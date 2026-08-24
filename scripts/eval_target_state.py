"""Phase 3 — offline replay+detect+track+target-state evaluation, run directly against
every video frame (no ROS, no frame drops) so throughput and CPU contention on this dev
machine don't distort the measurement — same rationale as the Phase 2 tracking design note's
offline numbers. Reports candidate/confirmed/expired/lost counts, mean time-to-confirm, and
isolated TargetStateManager.update() latency (Task 3.22/3.25).

    .venv-perception/bin/python scripts/eval_target_state.py \
        --video videos/robosub_test_holdout.mp4 --weights models/best.pt --conf 0.1
"""

import argparse
import statistics
import time

import cv2

from perception.detection.yolo_detector import YoloDetector
from perception.targets.state_manager import TargetStateManager
from perception.targets.types import TargetState
from perception.tracking.multi_object_tracker import MultiObjectTracker


def parse_args():
    p = argparse.ArgumentParser(description="Offline Phase 3 target-state evaluation on a real video.")
    p.add_argument("--video", required=True)
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.1, help="Matches detector_node.py's Phase 2 default.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--max-frames", type=int, default=100, help="Matches the Phase 2 design note's real-replay sample size.")
    p.add_argument("--gmc", default=None, choices=[None, "ecc", "sparse_lk"], help="Phase 3.5: enable global motion compensation in the tracker.")
    return p.parse_args()


def main():
    args = parse_args()

    detector = YoloDetector(args.weights)
    tracker = MultiObjectTracker()
    manager = TargetStateManager()

    motion_estimator = None
    if args.gmc is not None:
        from perception.tracking.motion import build_motion_estimator

        motion_estimator = build_motion_estimator(args.gmc)
    prev_gray = None

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {args.video!r}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    seen_target_ids = set()
    confirmed_target_ids = set()
    confirm_latency_by_id = {}
    first_seen_by_id = {}
    confirmed_duration_by_id = {}
    max_state_by_id = {}

    update_latencies_ms = []

    frame_idx = 0
    timestamp = 0.0
    while frame_idx < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.predict(frame, conf=args.conf, imgsz=args.imgsz)

        global_motion = None
        if motion_estimator is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                global_motion = motion_estimator.estimate(prev_gray, gray, exclude_boxes=[d.bbox_xyxy for d in detections])
            prev_gray = gray
            tracks = tracker.update(detections, timestamp=timestamp, global_motion=global_motion)
        else:
            tracks = tracker.update(detections, timestamp=timestamp)

        t0 = time.perf_counter()
        targets = manager.update(tracks, timestamp=timestamp)
        update_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for t in targets:
            seen_target_ids.add(t.target_id)
            if t.target_id not in first_seen_by_id:
                first_seen_by_id[t.target_id] = t.first_seen
            prev_max = max_state_by_id.get(t.target_id)
            if t.state == TargetState.CONFIRMED and t.target_id not in confirmed_target_ids:
                confirmed_target_ids.add(t.target_id)
                confirm_latency_by_id[t.target_id] = t.last_seen - first_seen_by_id[t.target_id]
            if t.state == TargetState.CONFIRMED:
                confirmed_duration_by_id[t.target_id] = t.last_seen - first_seen_by_id[t.target_id]
            max_state_by_id[t.target_id] = t.state if prev_max is None else prev_max

        frame_idx += 1
        timestamp += 1.0 / native_fps

    cap.release()

    expired_without_confirming = len(seen_target_ids - confirmed_target_ids)

    print(f"video: {args.video} ({frame_idx} frames processed, native_fps={native_fps:.2f})")
    print(f"total CANDIDATE targets ever created: {len(seen_target_ids)}")
    print(f"confirmed targets: {len(confirmed_target_ids)}")
    print(f"expired/never-confirmed targets: {expired_without_confirming}")
    if seen_target_ids:
        print(f"confirmation rate: {len(confirmed_target_ids) / len(seen_target_ids):.1%}")
    if confirm_latency_by_id:
        latencies = list(confirm_latency_by_id.values())
        print(f"mean time-to-confirm: {statistics.mean(latencies):.3f}s (n={len(latencies)})")
    if confirmed_duration_by_id:
        durations = list(confirmed_duration_by_id.values())
        print(f"mean confirmed duration (so far, no explicit LOST tracked in this offline run): {statistics.mean(durations):.3f}s")

    if update_latencies_ms:
        latencies_sorted = sorted(update_latencies_ms)
        p95_idx = int(len(latencies_sorted) * 0.95)
        print(
            f"TargetStateManager.update() latency: mean {statistics.mean(update_latencies_ms):.4f} ms, "
            f"p95 {latencies_sorted[min(p95_idx, len(latencies_sorted) - 1)]:.4f} ms, "
            f"max {max(update_latencies_ms):.4f} ms (n={len(update_latencies_ms)})"
        )


if __name__ == "__main__":
    main()
