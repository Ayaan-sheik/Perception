"""
Phase 2 — fine-tune YOLO11 on datasets/auv_props_v1 via transfer learning from COCO
pretrained weights.

Run:
    .venv-perception/bin/python scripts/train.py --run-name v1_baseline

Writes ultralytics' native run outputs (weights/best.pt, weights/last.pt, plots, curves,
results.csv) under training/<run-name>/, and a training/<run-name>/run_config.yaml with the
exact hyperparameters + hardware used, for reproducibility.
"""

import argparse
import platform
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "datasets" / "auv_props_v1" / "data.yaml"))
    p.add_argument("--model", default="yolo11n.pt", help="Pretrained checkpoint to fine-tune from.")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=1,
                    help="Dataloader workers. This machine (shared desktop, 15GB RAM) "
                         "destabilizes with ultralytics' default (8) — batch=8/workers=1 "
                         "is the previously-validated stable config, see training/v1_stratified/args.yaml.")
    p.add_argument("--patience", type=int, default=15, help="Early-stopping patience (epochs).")
    p.add_argument("--run-name", default="v1_baseline")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    training_dir = ROOT / "training"
    training_dir.mkdir(exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    model = YOLO(args.model)

    start = time.time()
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        device=device,
        project=str(training_dir),
        name=args.run_name,
        exist_ok=True,
        resume=args.resume,
        optimizer="auto",
        # Modest, realistic-range augmentation on top of ultralytics defaults; underwater-
        # specific color/turbidity augmentation is applied separately at the dataset level
        # (scripts/augment_underwater.py) rather than duplicated here.
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.1,
        scale=0.4,
        fliplr=0.5,
        mosaic=1.0,
    )
    wall_time_s = time.time() - start

    config_record = {
        "model_variant": args.model,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "epochs_requested": args.epochs,
        "patience": args.patience,
        "optimizer": "auto (ultralytics-selected)",
        "hardware": {
            "gpu": gpu_name,
            "os": platform.platform(),
            "torch": torch.__version__,
        },
        "wall_time_seconds": round(wall_time_s, 1),
        "pretrained_checkpoint": args.model,
        "data_yaml": args.data,
    }
    run_dir = training_dir / args.run_name
    with open(run_dir / "run_config.yaml", "w") as f:
        yaml.safe_dump(config_record, f, sort_keys=False)

    print(f"Training complete in {wall_time_s / 60:.1f} min. Results dir: {run_dir}")
    print(f"best.pt: {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
