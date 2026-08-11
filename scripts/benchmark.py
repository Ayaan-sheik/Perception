"""
Phase 2 — benchmark PyTorch vs ONNX Runtime (CUDA) vs TensorRT engine (if built) on THIS
machine's RTX 4050 laptop GPU. All numbers in this script's output are measured here, on
a dev laptop GPU — NEVER represent them as Jetson Orin NX numbers (no Orin NX exists in
this environment; see reports/deployment_benchmark.md for that explicit "NOT RUN").

Run:
    .venv-perception/bin/python scripts/benchmark.py --weights training/v1_baseline/weights/best.pt \
        --onnx models/best.onnx --engine models/best_fp16.engine
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
GPU_LABEL = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def percentile(values, p):
    return float(np.percentile(values, p))


def bench_pytorch(weights, imgsz, n_warmup, n_iters):
    from ultralytics import YOLO

    t_load0 = time.time()
    model = YOLO(weights)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    load_s = time.time() - t_load0

    dummy = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(n_warmup):
        model.predict(dummy, imgsz=imgsz, verbose=False)

    latencies = []
    for _ in range(n_iters):
        t0 = time.time()
        model.predict(dummy, imgsz=imgsz, verbose=False)
        latencies.append((time.time() - t0) * 1000)

    return {"backend": "PyTorch", "load_s": load_s, "latencies_ms": latencies}


def bench_onnxruntime(onnx_path, imgsz, n_warmup, n_iters):
    import onnxruntime as ort

    t_load0 = time.time()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, providers=providers)
    load_s = time.time() - t_load0
    input_name = sess.get_inputs()[0].name

    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(n_warmup):
        sess.run(None, {input_name: dummy})

    latencies = []
    for _ in range(n_iters):
        t0 = time.time()
        sess.run(None, {input_name: dummy})
        latencies.append((time.time() - t0) * 1000)

    return {"backend": f"ONNX Runtime ({sess.get_providers()[0]})", "load_s": load_s, "latencies_ms": latencies}


def bench_tensorrt(engine_path, imgsz, n_warmup, n_iters):
    import pycuda.autoinit  # noqa: F401
    import pycuda.driver as cuda
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    t_load0 = time.time()
    with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    load_s = time.time() - t_load0

    input_shape = (1, 3, imgsz, imgsz)
    d_input = cuda.mem_alloc(int(np.prod(input_shape)) * 4)
    output_name = engine.get_tensor_name(engine.num_io_tensors - 1)
    output_shape = context.get_tensor_shape(output_name)
    d_output = cuda.mem_alloc(int(np.prod(output_shape)) * 4)
    h_output = np.empty(output_shape, dtype=np.float32)

    context.set_tensor_address(engine.get_tensor_name(0), int(d_input))
    context.set_tensor_address(output_name, int(d_output))

    dummy = np.random.rand(*input_shape).astype(np.float32)
    stream = cuda.Stream()

    def run_once():
        cuda.memcpy_htod_async(d_input, dummy, stream)
        context.execute_async_v3(stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_output, d_output, stream)
        stream.synchronize()

    for _ in range(n_warmup):
        run_once()

    latencies = []
    for _ in range(n_iters):
        t0 = time.time()
        run_once()
        latencies.append((time.time() - t0) * 1000)

    return {"backend": "TensorRT", "load_s": load_s, "latencies_ms": latencies}


def summarize(result):
    lat = result["latencies_ms"]
    return {
        "backend": result["backend"],
        "load_time_s": round(result["load_s"], 3),
        "p50_ms": round(percentile(lat, 50), 2),
        "p95_ms": round(percentile(lat, 95), 2),
        "mean_ms": round(float(np.mean(lat)), 2),
        "fps": round(1000 / float(np.mean(lat)), 1),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=None)
    p.add_argument("--onnx", default=None)
    p.add_argument("--engine", default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--n-warmup", type=int, default=10)
    p.add_argument("--n-iters", type=int, default=100)
    args = p.parse_args()

    results = []
    if args.weights:
        print("Benchmarking PyTorch...")
        results.append(summarize(bench_pytorch(args.weights, args.imgsz, args.n_warmup, args.n_iters)))
    if args.onnx:
        print("Benchmarking ONNX Runtime...")
        results.append(summarize(bench_onnxruntime(args.onnx, args.imgsz, args.n_warmup, args.n_iters)))
    if args.engine:
        try:
            print("Benchmarking TensorRT...")
            results.append(summarize(bench_tensorrt(args.engine, args.imgsz, args.n_warmup, args.n_iters)))
        except ImportError as e:
            print(f"NOT RUN — TensorRT/pycuda not available: {e}")

    print(f"\n=== Benchmark results — {GPU_LABEL} (dev machine, NOT Orin NX) — imgsz={args.imgsz} ===")
    header = f"{'backend':35s} {'load_s':>8s} {'p50_ms':>8s} {'p95_ms':>8s} {'mean_ms':>8s} {'fps':>8s}"
    print(header)
    for r in results:
        print(f"{r['backend']:35s} {r['load_time_s']:>8} {r['p50_ms']:>8} {r['p95_ms']:>8} {r['mean_ms']:>8} {r['fps']:>8}")

    report_path = ROOT / "reports" / "deployment_benchmark.md"
    with open(report_path, "a") as f:
        f.write(f"\n## Benchmark run — {GPU_LABEL} (dev machine, NOT Orin NX), imgsz={args.imgsz}\n\n")
        f.write("| backend | load_s | p50_ms | p95_ms | mean_ms | fps |\n|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['backend']} | {r['load_time_s']} | {r['p50_ms']} | {r['p95_ms']} | {r['mean_ms']} | {r['fps']} |\n")
        f.write("\n**Jetson Orin NX benchmark: NOT RUN — no Orin NX hardware available in this "
                "environment.** The commands above are exactly reproducible on real Orin NX "
                "hardware once available (rebuild the TensorRT engine there first).\n")

    print(f"\nAppended to {report_path}")


if __name__ == "__main__":
    main()
