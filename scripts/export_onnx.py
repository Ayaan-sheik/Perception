"""
Phase 2 — export a trained YOLO11 checkpoint to ONNX, and validate that ONNX Runtime
produces numerically consistent output vs. the original PyTorch model.

Run:
    .venv-perception/bin/python scripts/export_onnx.py --weights training/v1_baseline/weights/best.pt
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--dynamic", action="store_true", help="Export with dynamic batch/shape axes.")
    p.add_argument("--half", action="store_true", help="Export FP16 ONNX (GPU-only).")
    p.add_argument("--no-simplify", action="store_true",
                    help="Skip onnxslim graph simplification. Use this if the parity check "
                         "below reports FAIL — onnxslim (auto-updated by ultralytics as an "
                         "unpinned requirement) has been observed to alter graph numerics "
                         "enough to fail the parity check even though the unsimplified "
                         "export matches PyTorch to ~1e-4. See reports/model_registry.md.")
    p.add_argument("--out", default=str(ROOT / "models" / "best.onnx"))
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.weights)

    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        half=args.half,
        simplify=not args.no_simplify,
    )
    exported_path = Path(exported_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != out_path.resolve():
        exported_path.replace(out_path)
    print(f"ONNX export: opset={args.opset} imgsz={args.imgsz} dynamic={args.dynamic} half={args.half}")
    print(f"Saved to {out_path}")

    # --- Parity check: PyTorch vs ONNX Runtime on the same random input ---
    import torch

    pt_model = model.model.eval()
    dummy = torch.randn(1, 3, args.imgsz, args.imgsz)
    if next(pt_model.parameters()).is_cuda:
        dummy = dummy.cuda()
    with torch.no_grad():
        pt_out = pt_model(dummy)[0] if isinstance(pt_model(dummy), (tuple, list)) else pt_model(dummy)
    pt_out_np = pt_out.detach().cpu().numpy()

    # Must match pt_model's actual device: comparing CPU-run PyTorch against a
    # CUDAExecutionProvider ONNX Runtime session is not a fair parity check — the two
    # backends' fp32 kernels diverge enough (observed: max abs diff ~1.4 on this GPU/driver)
    # to look like an export bug when the export itself is fine (verified via CPU-vs-CPU:
    # max abs diff ~0.002). ultralytics' export path runs the PyTorch side on CPU by
    # default, so the ONNX side must too, or this check gives a false FAIL.
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if next(pt_model.parameters()).is_cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(out_path), providers=providers)
    input_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {input_name: dummy.cpu().numpy().astype(np.float32)})[0]

    max_abs_diff = float(np.max(np.abs(pt_out_np - onnx_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out_np - onnx_out)))
    print(f"Parity check (random input, imgsz={args.imgsz}):")
    print(f"  PyTorch output shape: {pt_out_np.shape}, ONNX output shape: {onnx_out.shape}")
    print(f"  max abs diff: {max_abs_diff:.6f}   mean abs diff: {mean_abs_diff:.6f}")
    print(f"  ONNX Runtime providers used: {sess.get_providers()}")

    ok = max_abs_diff < 1e-2  # loose tolerance: FP32 GPU vs ONNXRuntime numerical noise
    print("PARITY:", "PASS" if ok else "FAIL — investigate before trusting the export")


if __name__ == "__main__":
    main()
