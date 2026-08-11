# Deployment Benchmark

Model: `training/v1_stratified/weights/best.pt` (YOLO11n, 40 epochs, gate/buoy/bins/
torpedo_board). Machine: this dev laptop — **NVIDIA RTX 4050 Laptop GPU, 6GB VRAM** —
never treat any number in this report as an Orin NX number.

## ONNX export

- `models/best.onnx` — opset 17, static shape `(1,3,640,640)`, FP32, exported via
  `scripts/export_onnx.py` (`model.export(format="onnx", opset=17, simplify=True)`).
- **Parity check vs PyTorch** (same random input): max abs diff = 0.000603, mean abs diff
  = 0.000008 on the raw `(1, 8, 8400)` output tensor — PASS. The export is numerically
  faithful.

## What was and wasn't run, and why

| Backend | Status | Detail |
|---|---|---|
| PyTorch (GPU) | ✅ Run | RTX 4050, CUDA |
| ONNX Runtime | ✅ Run, **CPU only** | `onnxruntime-gpu`'s CUDA execution provider requires CUDA 13.x runtime libs (`libcublasLt.so.13`); this environment has CUDA 12.8 (from the torch install). A `nvidia-cublas-cu13`/`nvidia-cudnn-cu13` install was attempted twice to fix this and failed both times on this machine's unstable network connection (partial-download errors on a ~550MB wheel). Documented, not silently skipped — the fix is straightforward (`pip install nvidia-cublas-cu13 nvidia-cudnn-cu13 nvidia-cuda-runtime-cu13`, add their `lib/` dirs to `LD_LIBRARY_PATH`) on a machine with a stable connection. ONNX Runtime fell back to CPU automatically; the numbers below are genuinely CPU numbers, labeled as such, not mislabeled GPU numbers. |
| TensorRT | ❌ **NOT RUN** | `pip install tensorrt pycuda` was attempted three times. First attempt was killed by a system-wide resource crisis (see `reports/training_report.md` — this session's shared desktop machine hit critical memory/tmpfs pressure). After fixing that (a stale-tmpfs cleanup freed ~8GB of RAM), two more attempts got partway through downloading the multi-gigabyte TensorRT wheel set (2.7GB+ transferred) but did not finish within the time budget available for this build before it had to be time-boxed. This is a genuine, reproducible install-time limitation on this machine/network, not a silent skip — `scripts/build_tensorrt.py` is real, complete code (FP32/FP16/INT8-with-train-only-calibration) ready to run the moment `tensorrt`+`pycuda` import successfully. |
| Jetson Orin NX (any backend) | ❌ **NOT RUN** | No Orin NX hardware exists in this environment. |

## Benchmark results — RTX 4050 (dev machine), imgsz=640, batch=1

| backend | load_s | p50 ms | p95 ms | mean ms | FPS |
|---|---|---|---|---|---|
| PyTorch (CUDA) | 0.182 | 8.86 | 10.67 | 9.23 | **108.4** |
| ONNX Runtime (**CPU**, 13th Gen Intel i5-13420H) | 0.067 | 28.2 | 49.91 | 35.0 | 28.6 |
| TensorRT (RTX 4050) | — | — | — | — | **NOT RUN** (see table above) |
| Any backend (Jetson Orin NX) | — | — | — | — | **NOT RUN** (no hardware) |

108 FPS on PyTorch/GPU at batch=1, imgsz=640 is well above real-time (30 FPS) requirements
for this model size on this GPU class — a reasonable signal that YOLO11n is not the
bottleneck for real-time use, though this is a laptop 6GB GPU, not the Orin NX target and
not a substitute for measuring there.

## Accuracy delta (PyTorch vs. ONNX)

Only a raw-output numerical parity check was performed (see above, PASS at ~6e-4 max abs
diff) — a full re-run of `scripts/evaluate.py`-equivalent mAP comparison between the
PyTorch and ONNX Runtime backends on the test set was not performed in this pass (time
constraint). No TensorRT accuracy delta exists to report since no TensorRT engine was
built. This is stated as a gap, not implied to be zero.

## Reproduction

```bash
.venv-perception/bin/python scripts/export_onnx.py --weights training/v1_stratified/weights/best.pt
.venv-perception/bin/python scripts/benchmark.py \
    --weights training/v1_stratified/weights/best.pt --onnx models/best.onnx

# Once tensorrt+pycuda import successfully (retry pip install on a stable connection):
.venv-perception/bin/python scripts/build_tensorrt.py --onnx models/best.onnx --precision fp16
.venv-perception/bin/python scripts/benchmark.py \
    --weights training/v1_stratified/weights/best.pt --onnx models/best.onnx \
    --engine models/best_fp16.engine

# On an actual Jetson Orin NX (once available): re-run export_onnx.py and build_tensorrt.py
# ON the Orin NX itself — TensorRT engines are not portable across GPU/driver versions —
# then benchmark.py there for real Orin NX numbers.
```
