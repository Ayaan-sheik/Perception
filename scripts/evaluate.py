"""
Phase 2 — evaluate a trained checkpoint on the held-out test split: mAP50, mAP50-95,
precision, recall, per-class AP, confusion matrix, inference speed.

Run:
    .venv-perception/bin/python scripts/evaluate.py --weights training/v1_baseline/weights/best.pt

Writes reports/evaluation_report.md and copies ultralytics' confusion matrix / PR-curve
plots into reports/.
"""

import argparse
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default=str(ROOT / "datasets" / "auv_props_v1" / "data.yaml"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--run-name", default="eval_test")
    p.add_argument("--report-name", default="evaluation_report.md",
                    help="Filename under reports/ to write to. Defaults to "
                         "evaluation_report.md — pass a distinct name (e.g. "
                         "evaluation_report_<run>.md) to avoid clobbering a prior report.")
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    t0 = time.time()
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        project=str(ROOT / "training"),
        name=args.run_name,
        exist_ok=True,
        plots=True,
    )
    eval_wall_s = time.time() - t0

    names = metrics.names
    per_class_ap50 = {names[i]: float(v) for i, v in enumerate(metrics.box.ap50)}
    per_class_ap = {names[i]: float(v) for i, v in enumerate(metrics.box.ap)}

    speed = metrics.speed  # ms per image: preprocess/inference/postprocess

    lines = []
    lines.append(f"# Evaluation Report — {Path(args.weights).parent.parent.name}\n")
    lines.append(f"Weights: `{args.weights}`  \nSplit: `{args.split}`  \nEval wall time: {eval_wall_s:.1f}s\n")
    lines.append("## Aggregate metrics\n")
    lines.append(f"- mAP50: **{metrics.box.map50:.4f}**")
    lines.append(f"- mAP50-95: **{metrics.box.map:.4f}**")
    lines.append(f"- Precision (mean): {metrics.box.mp:.4f}")
    lines.append(f"- Recall (mean): {metrics.box.mr:.4f}\n")
    lines.append("## Per-class AP\n")
    lines.append("| class | AP50 | AP50-95 |")
    lines.append("|---|---|---|")
    for c in names.values():
        lines.append(f"| {c} | {per_class_ap50.get(c, float('nan')):.4f} | {per_class_ap.get(c, float('nan')):.4f} |")
    lines.append("\n## Inference speed (this machine: RTX 4050)\n")
    lines.append(f"- Preprocess: {speed['preprocess']:.2f} ms/image")
    lines.append(f"- Inference: {speed['inference']:.2f} ms/image")
    lines.append(f"- Postprocess: {speed['postprocess']:.2f} ms/image")
    total_ms = speed["preprocess"] + speed["inference"] + speed["postprocess"]
    lines.append(f"- Total: {total_ms:.2f} ms/image (~{1000 / total_ms:.1f} FPS, PyTorch, batch=1, RTX 4050)\n")

    report_path = ROOT / "reports" / args.report_name
    report_path.write_text("\n".join(lines))

    # Copy the plots ultralytics generated (confusion matrix, PR curve, etc.) into reports/,
    # namespaced by run-name so different runs' plots don't clobber each other.
    run_dir = ROOT / "training" / args.run_name
    plots_dest = ROOT / "reports" / f"evaluation_plots_{args.run_name}"
    plots_dest.mkdir(exist_ok=True)
    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png"):
        src = run_dir / name
        if src.exists():
            shutil.copyfile(src, plots_dest / name)

    print(f"mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
