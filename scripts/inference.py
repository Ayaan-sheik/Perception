"""
Phase 2 — YOLO11 inference on an image, a directory of images, or a video/webcam.

Images/directories/webcam (unchanged behavior — uses ultralytics' built-in save):
    .venv-perception/bin/python scripts/inference.py --source path/to/image_or_dir \
        --weights models/best.pt --conf 0.25 --out results/

Video, with an explicit output file and REAL end-to-end pipeline FPS measurement
(read -> preprocess -> inference -> postprocess -> draw -> write, timed manually rather
than reusing a raw-model FPS benchmark):
    .venv-perception/bin/python scripts/inference.py \
        --weights models/best.pt --source path/to/video.mp4 \
        --output results/robosub_detection_demo.mp4 --conf 0.25

--weights defaults to a stock COCO-pretrained YOLO11n checkpoint (auto-downloaded by
ultralytics on first use) so this script is runnable before any custom training exists.
Once training (scripts/train.py) produces models/best.pt, point --weights there instead.
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args():
    p = argparse.ArgumentParser(description="Run YOLO11 inference on images/video/webcam.")
    p.add_argument("--source", required=True, help="Image path, directory, video path, or webcam index (e.g. 0).")
    p.add_argument("--weights", default="yolo11n.pt", help="Path to .pt weights (default: stock COCO yolo11n).")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    p.add_argument("--device", default=None, help="Device for inference, e.g. 0 (GPU) or cpu. Default: ultralytics auto-selects.")
    p.add_argument("--out", default="results", help="Directory to save annotated output into (images/dir/webcam mode).")
    p.add_argument("--output", default=None, help="Explicit output video file path (video mode). Enables the manual, timed frame-by-frame pipeline.")
    p.add_argument("--show", action="store_true", help="Also display results in a live window.")
    return p.parse_args()


def is_video_file(source: str) -> bool:
    return Path(source).suffix.lower() in VIDEO_EXTS


def run_video_pipeline(model, source, output_path, conf, imgsz, device, show):
    """Manual, per-frame loop so every pipeline stage (read/preprocess/inference/
    postprocess/draw/write) is actually executed and timed here — not delegated to
    ultralytics' internal batch-save path — so the FPS/latency reported are genuinely
    measured for this end-to-end video pipeline, not the raw-model benchmark number."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source!r}")

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), in_fps, (in_w, in_h))

    inference_ms = []
    frame_total_ms = []
    n = 0
    pipeline_t0 = time.time()

    while True:
        t_frame_start = time.time()

        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, conf=conf, imgsz=imgsz, device=device, verbose=False)
        r = results[0]
        inference_ms.append(r.speed["inference"])

        annotated = r.plot()  # draws boxes + class + confidence

        # Rolling end-to-end pipeline FPS, computed from actual elapsed wall time so far —
        # this is what gets overlaid and reported, not the raw per-inference-call number.
        elapsed = time.time() - pipeline_t0
        rolling_fps = (n + 1) / elapsed if elapsed > 0 else 0.0
        cv2.putText(annotated, f"FPS: {rolling_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

        writer.write(annotated)
        if show:
            cv2.imshow("AUV Perception - Inference", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        n += 1
        frame_total_ms.append((time.time() - t_frame_start) * 1000)
        if n % 25 == 0 or n == total_frames:
            print(f"  frame {n}/{total_frames or '?'} ({rolling_fps:.1f} FPS so far)")

    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    total_wall_s = time.time() - pipeline_t0
    inference_ms.sort()

    def percentile(vals, p):
        if not vals:
            return 0.0
        idx = min(len(vals) - 1, int(len(vals) * p / 100))
        return vals[idx]

    stats = {
        "frames": n,
        "input_resolution": f"{in_w}x{in_h}",
        "input_fps": round(in_fps, 2),
        "total_wall_s": round(total_wall_s, 2),
        "pipeline_fps": round(n / total_wall_s, 2) if total_wall_s > 0 else 0.0,
        "inference_only_mean_ms": round(sum(inference_ms) / len(inference_ms), 2) if inference_ms else 0.0,
        "inference_only_p50_ms": round(percentile(inference_ms, 50), 2),
        "inference_only_p95_ms": round(percentile(inference_ms, 95), 2),
        "frame_total_mean_ms": round(sum(frame_total_ms) / len(frame_total_ms), 2) if frame_total_ms else 0.0,
        "frame_total_p50_ms": round(percentile(sorted(frame_total_ms), 50), 2),
        "output_path": str(output_path),
    }
    return stats


def main():
    args = parse_args()

    model = YOLO(args.weights)

    if is_video_file(args.source) and args.output:
        print(f"Video pipeline mode: {args.source} -> {args.output}")
        stats = run_video_pipeline(
            model, args.source, args.output, args.conf, args.imgsz, args.device, args.show
        )
        print("\n=== End-to-end video pipeline results (measured, not the raw-model benchmark) ===")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        return

    # Webcam sources are passed as a bare int string (e.g. "0") — ultralytics expects an
    # actual int for device indices, not a numeric string, or it treats it as a filename.
    source = int(args.source) if args.source.isdigit() else args.source

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ultralytics always nests save dirs under its configured runs_dir when project is
    # relative, so resolve to an absolute path to save exactly where --out points.
    results = model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        project=str(out_dir.resolve().parent),
        name=out_dir.resolve().name,
        exist_ok=True,
        show=args.show,
        stream=True,
    )

    n = 0
    for r in results:
        n += 1
        names = r.names
        counts = {}
        for c in r.boxes.cls.tolist() if r.boxes is not None else []:
            counts[names[int(c)]] = counts.get(names[int(c)], 0) + 1
        print(f"frame {n}: {counts if counts else 'no detections'}")

    print(f"Done. {n} frame(s) processed. Annotated output saved under: {out_dir}")


if __name__ == "__main__":
    main()
