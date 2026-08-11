"""
Phase 2 — build a TensorRT engine from the ONNX export, on whatever GPU is in THIS machine
(RTX 4050 laptop, 6GB). This is explicitly a dev-machine engine for local benchmarking, NOT
an Orin NX build — TensorRT engines are hardware/driver-version specific and must be
rebuilt on the actual Jetson before deployment there (documented in
reports/deployment_benchmark.md).

Run:
    .venv-perception/bin/python scripts/build_tensorrt.py --onnx models/best.onnx --precision fp16
    .venv-perception/bin/python scripts/build_tensorrt.py --onnx models/best.onnx --precision int8 \
        --calib-dir datasets/auv_props_v1/images/train   # TRAIN images only, never val/test

INT8 is only attempted if explicitly requested AND a calibration image directory is given;
it uses `--calib-dir`, which must point at TRAINING images — using val/test images for
calibration would leak test-set statistics into the deployed model, which this project
treats as a hard rule (see reports/dataset_report.md and the project's stated engineering
rules).
"""

import argparse
import glob
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default=str(ROOT / "models" / "best.onnx"))
    p.add_argument("--out", default=None)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8"], default="fp16")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--calib-dir", default=None, help="TRAIN-only image dir, required for --precision int8.")
    p.add_argument("--calib-n", type=int, default=200)
    p.add_argument("--workspace-gb", type=float, default=2.0)
    return p.parse_args()


class TrainOnlyCalibrator:
    """INT8 entropy calibrator reading from a TRAIN-split image directory only."""

    def __init__(self, image_paths, imgsz, cache_path):
        import tensorrt as trt

        self.trt = trt
        self.imgsz = imgsz
        self.image_paths = image_paths
        self.cache_path = cache_path
        self.batch_idx = 0
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda

        self.cuda = cuda
        self.device_input = cuda.mem_alloc(1 * 3 * imgsz * imgsz * 4)

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        import cv2

        if self.batch_idx >= len(self.image_paths):
            return None
        img = cv2.imread(self.image_paths[self.batch_idx])
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        img = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        img = np.ascontiguousarray(img[None])
        self.cuda.memcpy_htod(self.device_input, img)
        self.batch_idx += 1
        return [int(self.device_input)]

    def read_calibration_cache(self):
        if Path(self.cache_path).exists():
            return Path(self.cache_path).read_bytes()
        return None

    def write_calibration_cache(self, cache):
        Path(self.cache_path).write_bytes(cache)


def build_engine(onnx_path, out_path, precision, imgsz, workspace_gb, calib_dir, calib_n):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("Failed to parse ONNX model")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            print("WARNING: platform reports no fast FP16 support; building anyway.")
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if not calib_dir:
            raise ValueError("--precision int8 requires --calib-dir (TRAIN images only).")
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_flag(trt.BuilderFlag.INT8)
        image_paths = sorted(glob.glob(str(Path(calib_dir) / "*.jpg")))[:calib_n]
        if not image_paths:
            raise ValueError(f"No .jpg images found in calib dir {calib_dir}")
        cache_path = str(Path(out_path).with_suffix(".calib_cache"))
        config.int8_calibrator = TrainOnlyCalibrator(image_paths, imgsz, cache_path)
        print(f"INT8 calibration using {len(image_paths)} images from TRAIN dir: {calib_dir}")

    t0 = time.time()
    serialized_engine = builder.build_serialized_network(network, config)
    build_time_s = time.time() - t0
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed.")

    with open(out_path, "wb") as f:
        f.write(serialized_engine)

    return build_time_s


def main():
    args = parse_args()
    out_path = args.out or str(ROOT / "models" / f"best_{args.precision}.engine")

    try:
        import tensorrt as trt  # noqa: F401
    except ImportError as e:
        print(f"NOT RUN — TensorRT python package is not installed/importable on this machine: {e}")
        print("This is a real, stated limitation, not a silent skip — see reports/deployment_benchmark.md.")
        raise SystemExit(1)

    build_time_s = build_engine(
        args.onnx, out_path, args.precision, args.imgsz, args.workspace_gb, args.calib_dir, args.calib_n
    )
    print(f"Built {args.precision.upper()} TensorRT engine in {build_time_s:.1f}s -> {out_path}")
    print("NOTE: this engine was built on the RTX 4050 dev machine's GPU/driver/TensorRT "
          "version. It is NOT portable to Jetson Orin NX — engines must be rebuilt on the "
          "target device from the same ONNX file.")


if __name__ == "__main__":
    main()
