# AUV Perception — Underwater Object Detection (Phase 3)

Real-time RoboSub prop detector (YOLO11 / Ultralytics) for gate, buoy, bins, and torpedo
board detection, built for eventual deployment on a Jetson Orin NX.

**Status**: this is an actively-built system, not a proposal. See `reports/` for what was
actually measured (and what's explicitly `NOT RUN` and why).

**The system currently ends at temporally-validated 2D targets.** It does NOT yet
implement — and none of the following exist anywhere in this repo, planned architecture
aside — a mission-planner `LOCKED` state, stereo depth, 3D localization/bearing/range,
bottom-camera optical flow, visual odometry, IMU/depth/altimeter fusion, an ESKF, or a world
model. Three distinct concepts, in order: a **Detection** is one frame's class/confidence/
bbox; a **Track** is a short-term image-plane association across a few frames (a track_id
does NOT mean a known object in world coordinates, and Phase 2 measured heavy fragmentation
on the current real test footage); a **Target** is a temporally validated perception-level
object, produced by Phase 3's `TargetStateManager` once a track_id has been observed
persistently/confidently enough (CANDIDATE → CONFIRMED → LOST) — CONFIRMED is a
perception-confidence concept, not the same as a future mission-planner `LOCKED` state. The
ROS2 pipeline (video replay → detector → tracker → target state) publishes temporally
validated 2D targets, and has been actually built, run, and tested end-to-end in a ROS 2
Humble container — see `ros2/perception_node/README.md` for the full runtime verification,
`reports/tracking_design_note.md` for the tracker selection rationale and Phase 2's honest,
measured tracking-quality results, and `perception/targets/state_manager.py` for the Phase 3
state-machine rationale and its documented interaction with Phase 2's tracking limitation.
See `reports/model_registry.md` for the active checkpoint and `reports/bins_data_plan.md`
for why `bins` remains unsolved (data, not code).

| Component | Status |
|---|---|
| 2D object detection (gate/buoy/bins/torpedo_board) | IMPLEMENTED, TESTED |
| `bins` class | **BLOCKED BY DATA** — 22 real instances, 0 in train (see below) |
| ONNX export | IMPLEMENTED, TESTED (parity-checked) |
| ROS2 video replay node | IMPLEMENTED, **TESTED** — see `ros2/perception_node/README.md` |
| ROS2 detector node (2D only) | IMPLEMENTED, **ROS2 EXECUTED AND VERIFIED** (Humble, containerized) |
| ROS2 multi-object tracker (ByteTrack, 2D, no ReID) | IMPLEMENTED, **ROS2 EXECUTED AND VERIFIED** — see `reports/tracking_design_note.md` for measured limitations |
| Target state manager (CANDIDATE/CONFIRMED/LOST) | IMPLEMENTED, **ROS2 EXECUTED AND VERIFIED** — see below; real-footage confirmation rate is low because Phase 2's tracker fragmentation dominates, honestly reported, not hidden |
| Mission-planner `LOCKED` state | NOT IMPLEMENTED |
| TensorRT / Jetson deployment | NOT RUN — see `reports/deployment_benchmark.md` |
| Image quality assessment / underwater enhancement | NOT IMPLEMENTED |
| Stereo depth / 3D localization / bearing-range | NOT IMPLEMENTED |
| Bottom-camera optical flow / metric velocity | NOT IMPLEMENTED |
| Visual odometry | NOT IMPLEMENTED |
| IMU / depth-sensor / altimeter integration | NOT IMPLEMENTED |
| State estimation (ESKF) | NOT IMPLEMENTED |
| World model | NOT IMPLEMENTED |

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
requirements-dev.txt        Test-only deps (pytest) — install alongside requirements-perception.txt
scripts/                    All phase 2 scripts (dataset, training, export, benchmarking)
perception/                 Reusable, non-ROS inference + tracking + target-state package:
                               detection/yolo_detector.py — the one inference code path
                                 CLI scripts, tests, and the ROS2 node share.
                               tracking/multi_object_tracker.py — ByteTrack-based
                                 multi-object tracker (Detection[] -> Track[]), no rclpy/
                                 YOLO imports; see reports/tracking_design_note.md.
                               targets/state_manager.py — Phase 3 TargetStateManager
                                 (Track[] -> Target[]), CANDIDATE/CONFIRMED/LOST, no rclpy/
                                 YOLO/tracking-algorithm imports.
tests/unit/                 pytest suite — see "Testing" below
datasets/
  raw/                      Downloaded source datasets, as-is (see reports/dataset_report.md)
  synthetic/                Compositing-generated synthetic data (clearly separate from real)
  auv_props_v2_realonly/    Active dataset — clean provenance, used to train the active baseline
models/                     best.pt / best.onnx — always the currently PROMOTED checkpoint;
                             see reports/model_registry.md for which training run that is and why
training/<run-name>/        ultralytics training run outputs (weights, curves, logs) — every
                             historical run is kept, not just the active one
ros2/perception_node/       ROS 2 nodes (video replay + detector + tracker) — built, run,
                             and tested in a containerized ROS 2 Humble env (ros2/docker/)
ros2/auv_perception_msgs/   Custom TrackedObject2D(Array) messages (persistent tracks) —
                             see reports/tracking_design_note.md for why a custom message
ros2/docker/                 Dockerfile + docker-compose.yml for the ROS 2 dev/runtime environment
reports/                    dataset/training/evaluation/failure/deployment/tracking reports;
                             reports/model_registry.md is the source of truth for the active model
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
.venv-perception/bin/pip install -r requirements-perception.txt -r requirements-dev.txt
```

Direct dependency versions are pinned to a compatible release (`~=X.Y`) in
`requirements-perception.txt`/`requirements-dev.txt`; the exact versions last verified
working on this machine are recorded in a comment at the top of each file. torch/torchvision
aren't pinned there (CUDA build must match the installed driver) — this machine's verified
versions are in the same comment block.

GPU used throughout: **NVIDIA RTX 4050 Laptop GPU, 6GB VRAM** (verified via
`torch.cuda.is_available()`). There is no Jetson Orin NX in this environment — see
`reports/deployment_benchmark.md`.

A Roboflow API key is required to pull the Roboflow-hosted datasets in `download_data.py`.
Put it in `.env` (gitignored): `ROBOFLOW_API_KEY=...`.

## Testing

```bash
.venv-perception/bin/pytest
```

All tests live under `tests/unit/` and run against `.venv-perception` (they import
`ultralytics`/`imagehash`, which aren't in the base `.venv`). As of this writing: 40 tests,
0 skipped (13 from Phase 0/1 + 13 tracking tests, `test_tracking.py`/`test_tracking_stress.py`
+ 14 Phase 3 target-state tests, `test_target_state.py`, covering CANDIDATE/CONFIRMED/LOST
transitions, candidate/lost timeouts and retention, confidence EMA, class-mismatch rejection,
irregular timestamps, and documented non-reassociation across a tracker ID change). A skip
here always means a missing optional dependency, never a silent pass — see each test's
docstring for what it actually checks and why. ROS-side tests (25, run inside the ROS 2
Humble container — see `ros2/perception_node/README.md`) are separate from this suite.

## Reproduction — full pipeline in order

The steps below reproduce the pipeline's history, including the original `v1_stratified`
run (step 5) — kept as-is because it's what actually happened and `training/v1_stratified/`
still exists. **It is not the active baseline.** `v1_stratified` was later found to have
synthetic-data leakage (`reports/leakage_validation_auv_props_v1.md`); `v2_real_only`
(trained on the leakage-fixed `datasets/auv_props_v2_realonly/`) is the current active
model — see `reports/model_registry.md` for the promotion and hash verification, and
`reports/dataset_integrity_status.md` for what "clean" does and doesn't mean here.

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

# 7. Export + deploy path (historical v1_stratified export shown for continuity with the
#    steps above; see "Active baseline" below for the command actually used today)
.venv-perception/bin/python scripts/export_onnx.py --weights training/v1_stratified/weights/best.pt
.venv-perception/bin/python scripts/build_tensorrt.py --onnx models/best.onnx --precision fp16
.venv-perception/bin/python scripts/benchmark.py \
    --weights training/v1_stratified/weights/best.pt --onnx models/best.onnx \
    --engine models/best_fp16.engine
```

Historical results for the original build: `training/v1_stratified/` (kept intact, superseded,
not deployed). TensorRT engine was not built in this pass (see `reports/deployment_benchmark.md`
for why and the exact commands to finish it).

### Active baseline: `v2_real_only`

```bash
# Promote a checkpoint to models/ (what was actually run for the current models/best.pt):
cp training/v2_real_only/weights/best.pt models/best.pt
.venv-perception/bin/python scripts/export_onnx.py --weights models/best.pt --no-simplify
```

`--no-simplify` is currently required: `ultralytics`' default `simplify=True` path
auto-installs `onnxslim`, which has been observed to alter this model's ONNX graph enough to
fail the script's own PyTorch-vs-ONNX parity check (verified independently of this
checkpoint — the same failure reproduces re-exporting `v1_stratified`). See
`reports/model_registry.md` for the measured parity numbers with and without this flag.

- mAP50 **0.6616**, mAP50-95 **0.4321** · gate 0.8354 · buoy 0.9902 · **bins 0.0000** · torpedo_board 0.8206
- `bins` remains **blocked by insufficient real training data** (22 real instances total, 0
  in train) — this is a data problem, not something the next training run or hyperparameter
  change will fix. See `reports/bins_data_plan.md`.

```bash
# 8. Video demo (see Quick Demo above for the one-command version)
.venv-perception/bin/python scripts/inference.py \
    --weights models/best.pt --source videos/robosub_test_holdout.mp4 \
    --output results/robosub_detection_demo.mp4 --conf 0.25 --device 0
```

## Reports

- `reports/model_registry.md` — **source of truth for the active checkpoint**: hashes,
  provenance, promotion history, per-checkpoint metrics
- `reports/dataset_report.md` — sources, licenses, class remapping, split methodology, QA results
- `reports/dataset_integrity_status.md` — what's actually leakage-verified vs. a known,
  unresolved limitation (near-duplicate cross-split frames)
- `reports/bins_data_plan.md` — why `bins` is blocked by data, and what real data would fix it
- `reports/training_report.md` — training configuration + run outcome
- `reports/evaluation_report.md`, `reports/evaluation_report_v2_real_only.md`,
  `reports/baseline_reverify_*.md` — mAP/precision/recall/per-class AP/confusion
  matrix/speed, per checkpoint (see the "Report index" note in `model_registry.md` for how
  these relate)
- `reports/failure_analysis.md` — what the model gets wrong and why
- `reports/deployment_benchmark.md` — PyTorch/ONNX/TensorRT benchmarks (RTX 4050), Orin NX status
- `reports/video_demo.md` — end-to-end video inference demo, real pipeline FPS, visual failure cases
- `reports/tracking_design_note.md` — tracker (ByteTrack) selection rationale vs. SORT/
  BoT-SORT/DeepSORT, the confidence-threshold interaction decision, a real semantics bug
  found and fixed during validation, and honest measured tracking-quality results (including
  a real, unresolved limitation on the current test footage)
- `perception/targets/state_manager.py` (module docstring) — Phase 3 target-state design:
  CANDIDATE/CONFIRMED/LOST transition rules, timing rationale (time-based, not frame-count-
  based), identity/reassociation policy, and how Phase 2's tracking limitation interacts with
  it. `ros2/perception_node/README.md` has the ROS-side Phase 3 topics/messages/parameters.

## Known, stated limitations (see reports for detail)

- No real ZED 2i / actual-AUV pool footage anywhere in this dataset — all real data is
  third-party RoboSub teams' pool-test footage. Architecture supports adding a `real_zed2i`
  source the same way once available.
- `bins` and `torpedo_board` are severely underrepresented in real data; synthetic
  compositing (real crops on real backgrounds) was used to supplement them — see the
  dataset and failure-analysis reports for exactly how much this helped.
- ROS 2 nodes are built, run, and tested in a Humble container (`ros2/docker/`) — real,
  not simulated — but only against recorded video replay, never a physical camera, and only
  CPU inference (no GPU passthrough into the container in this phase). See
  `ros2/perception_node/README.md` for exact measured throughput/latency and its caveats.
- Multi-object tracking (ByteTrack) works well when frame-to-frame box overlap exists (a
  10-frame, zero-ID-switch sequence was observed on real footage), but on the specific test
  video available (fast camera panning at ~10 FPS, apparent per-frame displacement often
  exceeding object size), average track persistence is short — a real, measured limitation
  of plain IoU-based tracking on this footage, not a simulated success. See
  `reports/tracking_design_note.md` for the exact numbers and why camera-motion
  compensation (deliberately out of scope) would be the fix.
- Phase 3's target-state manager correctly implements time-based CANDIDATE/CONFIRMED/LOST
  logic (verified by 14 deterministic core tests + 8 ROS integration tests), but on real
  `videos/robosub_test_holdout.mp4` footage, confirmation rate is low (~3% of created
  candidates confirmed, offline measurement over 100 frames — see
  `scripts/eval_target_state.py`) because most upstream tracks live only 1-2 frames (the
  Phase 2 limitation above) and never accumulate enough persistent observations to confirm.
  This is the state machine correctly filtering unreliable tracks, not a Phase 3 bug — see
  `perception/targets/state_manager.py` for the full honest account and why confirmation
  thresholds were not lowered just to make this number look better.
- TensorRT/Orin NX benchmarks, where present, were run on the dev machine's RTX 4050, never
  on Orin NX hardware — those numbers are explicitly not portable performance claims.
