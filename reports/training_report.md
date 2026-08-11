# Training Report — `v1_stratified`

## Configuration

| Parameter | Value |
|---|---|
| Model | YOLO11n (`yolo11n.pt`, COCO-pretrained, transfer learning — not trained from scratch) |
| Image size | 640 |
| Batch size | 8 |
| Dataloader workers | 1 |
| Epochs requested / completed | 40 / 40 (no early stop — patience=15 never triggered) |
| Optimizer | `auto` → ultralytics selected AdamW, lr0≈0.00125, momentum=0.9 |
| Augmentation | ultralytics defaults + hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, degrees=5, translate=0.1, scale=0.4, fliplr=0.5, mosaic=1.0 |
| Hardware | NVIDIA RTX 4050 Laptop GPU, 6GB VRAM |
| Wall time | 3,654.6s (~61 min) |
| Data | `datasets/auv_props_v1/data.yaml` — 8,836 train / 1,259 val / 1,554 test images |

Full per-epoch metrics: `training/v1_stratified/results.csv`. Weights:
`training/v1_stratified/weights/{best,last}.pt`.

## Why batch=8/workers=1 instead of a larger batch/worker count

This machine is a **shared desktop**, not a dedicated training box — it was running under
real memory pressure from the user's other applications throughout this session (15GB
total RAM, often ~10GB+ already in use before training started). At the default
batch=16/workers=8, three separate training attempts were killed — twice by whatever
external process-supervision exists in this environment, once by genuine swap thrashing
(observed: per-batch time exploded from ~0.13s to 80–150s, with swap at 14/15GB used, RAM
available down to ~150MB, before the run was manually killed to protect the rest of the
system). Dropping to batch=8/workers=1 reduced the memory footprint enough to run stably
to completion. This is a real operational constraint, documented rather than hidden — the
`--batch`/`--workers` flags in `scripts/train.py` are there for anyone training on a less
contended machine to use larger values.

## Training history highlights

An earlier training attempt (`v1_baseline`, before the split-stratification fix described
in `reports/dataset_report.md`) reached epoch 25/60 (best checkpoint epoch 21, val mAP50≈
0.51) before that same resource instability forced abandoning it. Its `gate` test mAP50 was
**0.003** — diagnosed as a train/test domain mismatch from an unstratified split, not a
model or data-volume problem (see `reports/dataset_report.md` and `reports/
failure_analysis.md`). That run's dataset and checkpoints were discarded in favor of this
one, trained from scratch on the corrected, source-stratified split plus the synthetic
bins/torpedo_board composites.

`v1_stratified` trained cleanly for the full 40 epochs with generally decreasing box/cls/dfl
loss and val mAP50 fluctuating in the 0.57–0.71 range through the back half of training
(see `results.csv`) — consistent with a small, imbalanced dataset rather than a smoothly
converging large one, but with no divergence or collapse.

## Result

See `reports/evaluation_report.md` for the held-out **test**-split numbers (the ones that
matter) — training-time val metrics above are for monitoring only.
