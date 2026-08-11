# AUV Perception — Underwater Object Detection (Phase 2)

Real-time RoboSub prop detector (YOLO11 / Ultralytics) for gate, buoy, bins, and torpedo
board detection, built for eventual deployment on a Jetson Orin NX.

**Status**: this is an actively-built system, not a proposal. See `reports/` for what was
actually measured (and what's explicitly `NOT RUN` and why).

## Quick Demo

Run the trained detector on any video with one command — auto-uses `models/best.pt` on the
RTX 4050 GPU, displays detections live, and saves the annotated output:

```bash
./run_detection.sh videos/robosub_test_holdout.mp4
```

Output is saved to `results/demos/<video-name>_detected.mp4`. Verified working end-to-end
(see `reports/video_demo.md`).

```bash
./run_detection.sh /path/to/your_video.mp4          # any video, quotes handle spaces in paths
./run_detection.sh /path/to/your_video.mp4 0.5       # override confidence threshold (default 0.25)
./run_detection.sh /path/to/your_video.mp4 0.25 960  # also override image size (default 640)
./run_detection.sh webcam                            # best-effort live webcam (untested hardware)
```

## Repo layout

```
week1_perception.py         Original Week 1 OpenCV demo — untouched, still uses .venv/
requirements.txt            Week 1 deps (opencv-python, numpy) — untouched

requirements-perception.txt Phase 2 deps — install into .venv-perception (see below)
scripts/                    All phase 2 scripts (dataset, training, export, benchmarking)
datasets/
  raw/                      Downloaded source datasets, as-is (see reports/dataset_report.md)
  synthetic/                Compositing-generated synthetic data (clearly separate from real)
  auv_props_v1/             Final merged YOLO-format dataset used for training
models/                     best.pt / best.onnx / best_fp16.engine
training/<run-name>/        ultralytics training run outputs (weights, curves, logs)
ros2/perception_node/       ROS 2 node — written, NOT RUN (no ROS 2 on this machine)
reports/                    dataset/training/evaluation/failure/deployment reports
```

## Environment setup

Two separate Python environments exist in this repo — do not mix them:

- `.venv` (Python 3.14): Week 1 only (`opencv-python`, `numpy`). Untouched.
- `.venv-perception` (Python 3.11): everything in Phase 2. Python 3.11 was chosen over the
  system's 3.14 because the ML deployment stack (onnxruntime-gpu, tensorrt, pycuda) has
  much more mature 3.11 support.

```bash
~/.local/bin/python3.11 -m venv .venv-perception
.venv-perception/bin/pip install --upgrade pip
.venv-perception/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv-perception/bin/pip install -r requirements-perception.txt
```

GPU used throughout: **NVIDIA RTX 4050 Laptop GPU, 6GB VRAM** (verified via
`torch.cuda.is_available()`). There is no Jetson Orin NX in this environment — see
`reports/deployment_benchmark.md`.

A Roboflow API key is required to pull the Roboflow-hosted datasets in `download_data.py`.
Put it in `.env` (gitignored): `ROBOFLOW_API_KEY=...`.

## Reproduction — full pipeline in order

```bash
# 1. Baseline inference (stock COCO YOLO11n — sanity-checks the pipeline; won't detect
#    RoboSub props yet, that requires the trained weights from step 5)
.venv-perception/bin/python scripts/inference.py --source path/to/image_or_video \
    --weights models/yolo11n.pt --out results/baseline

# 2. Pull real datasets
.venv-perception/bin/python scripts/download_data.py --all

# 3. Merge + split (scene-based, leakage-checked) into datasets/auv_props_v1/
.venv-perception/bin/python scripts/prepare_dataset.py
.venv-perception/bin/python scripts/validate_dataset.py
.venv-perception/bin/python scripts/visualize_dataset.py

# 4. (Iteration step) generate synthetic compositing data for underrepresented classes
.venv-perception/bin/python scripts/augment_underwater.py --n-images 400

# 5. Train (lower --batch/--workers on a memory-constrained/shared machine — see
#    reports/training_report.md for why this build used batch=8/workers=1)
.venv-perception/bin/python scripts/train.py --run-name v1_stratified --epochs 40 --batch 8 --workers 1

# 6. Evaluate on held-out test split
.venv-perception/bin/python scripts/evaluate.py --weights training/v1_stratified/weights/best.pt

# 7. Export + deploy path
.venv-perception/bin/python scripts/export_onnx.py --weights training/v1_stratified/weights/best.pt
.venv-perception/bin/python scripts/build_tensorrt.py --onnx models/best.onnx --precision fp16
.venv-perception/bin/python scripts/benchmark.py \
    --weights training/v1_stratified/weights/best.pt --onnx models/best.onnx \
    --engine models/best_fp16.engine
```

Actual results for this build: `training/v1_stratified/`, `models/best.pt`, `models/best.onnx`.
TensorRT engine was not built in this pass (see `reports/deployment_benchmark.md` for why
and the exact commands to finish it).

```bash
# 8. Video demo (see Quick Demo above for the one-command version)
.venv-perception/bin/python scripts/inference.py \
    --weights models/best.pt --source videos/robosub_test_holdout.mp4 \
    --output results/robosub_detection_demo.mp4 --conf 0.25 --device 0
```

## Reports

- `reports/dataset_report.md` — sources, licenses, class remapping, split methodology, QA results
- `reports/training_report.md` — training configuration + run outcome
- `reports/evaluation_report.md` — mAP/precision/recall/per-class AP/confusion matrix/speed
- `reports/failure_analysis.md` — what the model gets wrong and why
- `reports/deployment_benchmark.md` — PyTorch/ONNX/TensorRT benchmarks (RTX 4050), Orin NX status
- `reports/video_demo.md` — end-to-end video inference demo, real pipeline FPS, visual failure cases

## Known, stated limitations (see reports for detail)

- No real ZED 2i / actual-AUV pool footage anywhere in this dataset — all real data is
  third-party RoboSub teams' pool-test footage. Architecture supports adding a `real_zed2i`
  source the same way once available.
- `bins` and `torpedo_board` are severely underrepresented in real data; synthetic
  compositing (real crops on real backgrounds) was used to supplement them — see the
  dataset and failure-analysis reports for exactly how much this helped.
- ROS 2 node is written but not run (no ROS 2 install on this machine).
- TensorRT/Orin NX benchmarks, where present, were run on the dev machine's RTX 4050, never
  on Orin NX hardware — those numbers are explicitly not portable performance claims.
