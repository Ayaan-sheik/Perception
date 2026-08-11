#!/usr/bin/env bash
# One-command wrapper around scripts/inference.py for the trained AUV prop detector.
#
# Usage:
#   ./run_detection.sh /path/to/video.mp4
#   ./run_detection.sh "/path/with spaces/video.mp4"
#   ./run_detection.sh webcam
#   ./run_detection.sh /path/to/video.mp4 0.5      # override confidence (default 0.25)
#   ./run_detection.sh /path/to/video.mp4 0.25 960 # override confidence + imgsz
#
# Always uses models/best.pt on the RTX 4050 GPU, displays the annotated video live, and
# saves the annotated output to results/demos/<input-name>_detected.mp4.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="$SCRIPT_DIR/.venv-perception/bin/python"
WEIGHTS="$SCRIPT_DIR/models/best.pt"
OUT_DIR="$SCRIPT_DIR/results/demos"
CONF="0.25"
IMGSZ="640"

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <video_path|webcam> [confidence] [imgsz]"
    echo "  ./run_detection.sh videos/robosub_test_holdout.mp4"
    echo "  ./run_detection.sh webcam"
    exit 1
fi

SOURCE="$1"
CONF="${2:-$CONF}"
IMGSZ="${3:-$IMGSZ}"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: perception environment not found at .venv-perception/ (see README.md 'Environment setup')"
    exit 1
fi

if [ ! -f "$WEIGHTS" ]; then
    echo "ERROR: model not found: $WEIGHTS"
    exit 1
fi

CUDA_OK="$("$PYTHON_BIN" -c "import torch; print('yes' if torch.cuda.is_available() else 'no')" 2>/dev/null || echo "error")"
if [ "$CUDA_OK" = "error" ]; then
    echo "ERROR: could not check CUDA availability — is torch installed correctly in .venv-perception?"
    exit 1
elif [ "$CUDA_OK" != "yes" ]; then
    echo "ERROR: CUDA is unavailable (torch.cuda.is_available() == False). This script requires the GPU."
    exit 1
fi

mkdir -p "$OUT_DIR"

if [ "$SOURCE" = "webcam" ]; then
    echo "Model:      $WEIGHTS"
    echo "Source:     webcam (device 0)"
    echo "Confidence: $CONF   Image size: $IMGSZ   Device: GPU 0"
    echo "(Webcam support is best-effort — this dev machine was not verified to have a"
    echo " physical camera attached. Press 'q' in the video window to stop.)"
    echo
    exec "$PYTHON_BIN" scripts/inference.py \
        --weights "$WEIGHTS" --source 0 --conf "$CONF" --imgsz "$IMGSZ" \
        --device 0 --out "$OUT_DIR/webcam" --show
fi

if [ ! -f "$SOURCE" ]; then
    echo "ERROR: video not found: $SOURCE"
    exit 1
fi

BASENAME="$(basename -- "$SOURCE")"
STEM="${BASENAME%.*}"
OUTPUT="$OUT_DIR/${STEM}_detected.mp4"

echo "Input:      $SOURCE"
echo "Model:      $WEIGHTS"
echo "Confidence: $CONF   Image size: $IMGSZ   Device: GPU 0 (RTX 4050)"
echo "Output:     $OUTPUT"
echo

"$PYTHON_BIN" scripts/inference.py \
    --weights "$WEIGHTS" \
    --source "$SOURCE" \
    --output "$OUTPUT" \
    --conf "$CONF" \
    --imgsz "$IMGSZ" \
    --device 0 \
    --show

echo
echo "Done. Annotated video saved to: $OUTPUT"
