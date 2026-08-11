"""
Triages sampled frames for target-class presence using the existing trained detector,
READ-ONLY (models/best.pt is only ever passed to ultralytics' YOLO(...).predict() here —
never .train()/.export()/any write path — so this script cannot modify the model).

IMPORTANT — these are machine-suggested triage tags from a KNOWN-IMPERFECT model, not
ground truth. models/best.pt is strong on gate/buoy/torpedo_board but the bins class is
essentially non-functional (test mAP50=0.019, see reports/bins_failure_diagnosis.md) —
so bins detections here are surfaced at very low confidence deliberately, for a human to
look at, not because they are trustworthy. Every frame this script buckets into
frames/candidates/ still requires human annotation before it can enter any training set.

Bucketing logic (recall-oriented, conf=0.15 default -- looser than scripts/inference.py's
0.25 default, since missing a real bins frame is worse than flagging an empty one):
  - any gate/buoy/torpedo_board detection above --conf      -> candidates/, tag target_present
  - any bins detection down to --bins-conf (default 0.05)   -> candidates/, tag possible_bins
                                                                 (flagged prominently -- highest
                                                                 value class per project priority)
  - no detections, frame still passed the earlier underwater-segment filter
    (i.e. it's in frames/sampled/ at all)                    -> candidates/, tag general_underwater
  - frame fails a basic blank/featureless check (near-zero
    pixel variance -- likely a segment-detector false positive) -> rejected/

Usage:
    .venv-perception/bin/python perception_data_collection/scripts/filter_targets.py \
        --frames-dir perception_data_collection/frames/sampled \
        --candidates-dir perception_data_collection/frames/candidates \
        --rejected-dir perception_data_collection/frames/rejected \
        --weights models/best.pt
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

BINS_CLASS_NAME = "bins"
BLANK_VARIANCE_FLOOR = 50.0  # grayscale pixel variance below this = featureless/blank frame


def is_blank(frame_path: Path) -> bool:
    img = cv2.imread(str(frame_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return True
    return float(img.var()) < BLANK_VARIANCE_FLOOR


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames-dir", required=True)
    p.add_argument("--candidates-dir", required=True)
    p.add_argument("--rejected-dir", required=True)
    p.add_argument("--weights", default="models/best.pt")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--bins-conf", type=float, default=0.05)
    args = p.parse_args()

    frames_dir = Path(args.frames_dir)
    candidates_dir = Path(args.candidates_dir)
    rejected_dir = Path(args.rejected_dir)
    candidates_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)  # read-only: .predict() only, never .train()/.export()
    names = model.names

    frame_paths = sorted(frames_dir.glob("*.jpg"))
    results_log = []
    counts = {"target_present": 0, "possible_bins": 0, "general_underwater": 0, "rejected_blank": 0}

    for frame_path in frame_paths:
        if is_blank(frame_path):
            shutil.copy2(frame_path, rejected_dir / frame_path.name)
            results_log.append({"frame": str(frame_path), "bucket": "rejected", "reason": "blank/low-variance", "detections": []})
            counts["rejected_blank"] += 1
            continue

        pred = model.predict(source=str(frame_path), conf=args.bins_conf, verbose=False)[0]
        detections = []
        has_target = False
        has_bins = False
        for box in pred.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            cls_name = names[cls_id]
            detections.append({"class": cls_name, "confidence": round(conf, 3), "bbox": [round(x, 1) for x in box.xyxy[0].tolist()]})
            if cls_name == BINS_CLASS_NAME and conf >= args.bins_conf:
                has_bins = True
            elif cls_name != BINS_CLASS_NAME and conf >= args.conf:
                has_target = True

        if has_bins:
            bucket, tag = "candidates", "possible_bins"
            dest = candidates_dir
            counts["possible_bins"] += 1
        elif has_target:
            bucket, tag = "candidates", "target_present"
            dest = candidates_dir
            counts["target_present"] += 1
        else:
            bucket, tag = "candidates", "general_underwater"
            dest = candidates_dir
            counts["general_underwater"] += 1

        shutil.copy2(frame_path, dest / frame_path.name)
        results_log.append({
            "frame": str(frame_path), "bucket": bucket, "tag": tag,
            "detections": detections,
            "model_weights": args.weights,
            "model_weights_note": "known weak on bins (test mAP50=0.019, see reports/bins_failure_diagnosis.md) -- treat bins detections as low-confidence triage signal only",
            "requires_human_review": True,
        })

    out_json = Path(args.candidates_dir).parent.parent / "metadata" / "target_filter_results.json"
    out_json.write_text(json.dumps({"weights": args.weights, "conf": args.conf, "bins_conf": args.bins_conf, "counts": counts, "frames": results_log}, indent=2))

    print(f"Processed {len(frame_paths)} frames")
    for k, v in counts.items():
        marker = " *** HIGH VALUE - BINS ***" if k == "possible_bins" and v > 0 else ""
        print(f"  {k}: {v}{marker}")


if __name__ == "__main__":
    main()
