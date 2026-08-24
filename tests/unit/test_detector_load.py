"""Smoke test: the promoted checkpoint loads and produces a valid, standardized detection
output on one real image. See reports/model_registry.md for why this checkpoint (not
models/best.pt) is the one under test."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
BASELINE_WEIGHTS = ROOT / "training" / "v2_real_only" / "weights" / "best.pt"
SAMPLE_IMAGE_DIR = ROOT / "datasets" / "auv_props_v2_realonly" / "images" / "test"
CLASS_NAMES = {"gate", "buoy", "bins", "torpedo_board"}


def _sample_image():
    images = sorted(SAMPLE_IMAGE_DIR.glob("*.jpg"))
    if not images:
        pytest.skip(f"no sample images found under {SAMPLE_IMAGE_DIR}")
    return images[0]


def test_baseline_weights_exist():
    assert BASELINE_WEIGHTS.exists(), f"baseline checkpoint missing: {BASELINE_WEIGHTS}"


def test_detector_loads_and_runs():
    ultralytics = pytest.importorskip("ultralytics")
    from perception.detection.yolo_detector import YoloDetector

    detector = YoloDetector(BASELINE_WEIGHTS)
    assert set(detector.class_names.values()) == CLASS_NAMES

    image_path = _sample_image()
    detections = detector.predict(str(image_path), conf=0.1)

    for det in detections:
        assert det.class_name in CLASS_NAMES
        assert 0.0 <= det.confidence <= 1.0
        x1, y1, x2, y2 = det.bbox_xyxy
        assert x1 < x2 and y1 < y2


def test_detector_returns_empty_list_not_crash_on_zero_detections():
    pytest.importorskip("ultralytics")
    from perception.detection.yolo_detector import YoloDetector

    detector = YoloDetector(BASELINE_WEIGHTS)
    image_path = _sample_image()
    # conf=0.999 is expected to filter out every detection on this checkpoint/image.
    detections = detector.predict(str(image_path), conf=0.999)
    assert detections == []
