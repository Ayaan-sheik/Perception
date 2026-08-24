"""Phase 3.5 Task 3.5.18 — dump a handful of frames with track ID / class / bbox overlays
for manual inspection of ID merges/switches (Task 3.5.17). Debug-only tool; not wired into
any runtime path. Does not commit output video, only a few PNG frames to a scratch dir.

    .venv-perception/bin/python scripts/dump_tracking_overlay.py \
        --video videos/robosub_test_holdout.mp4 --gmc ecc --out /tmp/.../overlay
"""

import argparse
import os

import cv2

from perception.detection.yolo_detector import YoloDetector
from perception.tracking.multi_object_tracker import MultiObjectTracker


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="videos/robosub_test_holdout.mp4")
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--gmc", default=None, choices=[None, "ecc", "sparse_lk"])
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=10, help="dump 1 of every N frames")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    detector = YoloDetector(args.weights)
    tracker = MultiObjectTracker()

    motion_estimator = None
    if args.gmc is not None:
        from perception.tracking.motion import build_motion_estimator

        motion_estimator = build_motion_estimator(args.gmc)

    cap = cv2.VideoCapture(args.video)
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0

    prev_gray = None
    frame_idx = 0
    timestamp = 0.0
    id_colors = {}
    import random

    rng = random.Random(0)

    while frame_idx < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.predict(frame, conf=args.conf, imgsz=640)

        global_motion = None
        if motion_estimator is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                global_motion = motion_estimator.estimate(prev_gray, gray, exclude_boxes=[d.bbox_xyxy for d in detections])
            prev_gray = gray
            tracks = tracker.update(detections, timestamp=timestamp, global_motion=global_motion)
        else:
            tracks = tracker.update(detections, timestamp=timestamp)

        if frame_idx % args.every == 0:
            vis = frame.copy()
            for t in tracks:
                if t.track_id not in id_colors:
                    id_colors[t.track_id] = tuple(rng.randint(50, 255) for _ in range(3))
                color = id_colors[t.track_id]
                x1, y1, x2, y2 = [int(v) for v in t.bbox_xyxy]
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                label = f"id={t.track_id} {t.class_name} {t.confidence:.2f}"
                cv2.putText(vis, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            gm_txt = f"gmc={args.gmc} valid={global_motion.valid if global_motion else 'n/a'}"
            cv2.putText(vis, gm_txt, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(os.path.join(args.out, f"frame_{frame_idx:04d}.png"), vis)

        frame_idx += 1
        timestamp += 1.0 / native_fps

    cap.release()
    print(f"wrote overlay frames to {args.out}")


if __name__ == "__main__":
    main()
