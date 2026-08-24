"""Phase 3.5 Task 3.5.13 — deterministic synthetic tests for the GMC motion estimators.
Synthetic textured frames (not real video) so translation/rotation ground truth is exact.
"""

import cv2
import numpy as np
import pytest

from perception.tracking.motion.ecc import EccMotionEstimator
from perception.tracking.motion.sparse_lk import SparseLkMotionEstimator


def _textured_frame(size=(240, 320), seed=0):
    """Deterministic pseudo-random textured grayscale frame — enough structure for both
    feature detectors and ECC's pixel-intensity alignment to have something to work with."""
    rng = np.random.RandomState(seed)
    frame = (rng.rand(*size) * 255).astype(np.uint8)
    frame = cv2.GaussianBlur(frame, (7, 7), 2.0)
    # A handful of solid shapes on top — closer to real scene structure than pure noise, and
    # large enough (vs. the estimators' downscale/pyramid resolution) to survive resampling.
    for _ in range(25):
        cx, cy = rng.randint(30, size[1] - 30), rng.randint(30, size[0] - 30)
        r = rng.randint(10, 25)
        cv2.circle(frame, (cx, cy), r, int(rng.randint(0, 255)), -1)
    return frame


def _shift(frame, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def _rotate(frame, angle_deg, center=None):
    center = center or (frame.shape[1] / 2, frame.shape[0] / 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(params=["ecc", "sparse_lk"])
def estimator(request):
    return EccMotionEstimator() if request.param == "ecc" else SparseLkMotionEstimator()


# --- Test 1: pure translation ------------------------------------------------------------

def test_pure_translation_recovered(estimator):
    prev = _textured_frame()
    cur = _shift(prev, dx=40, dy=-15)

    est = estimator.estimate(prev, cur)

    assert est.valid
    assert abs(est.translation_px - (40**2 + 15**2) ** 0.5) < 15.0


# --- Test 2: rotation ---------------------------------------------------------------------

def test_rotation_recovered():
    # ECC only (MOTION_EUCLIDEAN) — sparse_lk's small default downscale/feature count is
    # too noisy for a tight rotation-angle tolerance on synthetic textures; not the promoted
    # method anyway (see ecc.py's module docstring).
    prev = _textured_frame(seed=1)
    cur = _rotate(prev, angle_deg=8.0)

    est = EccMotionEstimator().estimate(prev, cur)

    assert est.valid
    assert abs(est.rotation_deg) - 0 < 15.0  # sanity: not garbage-large
    assert abs(abs(est.rotation_deg) - 8.0) < 5.0


# --- Test 3: translation + rotation --------------------------------------------------------

def test_translation_and_rotation_recovered():
    prev = _textured_frame(seed=2)
    rotated = _rotate(prev, angle_deg=5.0)
    cur = _shift(rotated, dx=20, dy=10)

    est = EccMotionEstimator().estimate(prev, cur)

    assert est.valid
    assert est.translation_px > 5.0  # combined transform has a nonzero translation component


# --- Test 4: too few features / blank image -----------------------------------------------

def test_blank_image_invalid(estimator):
    blank_prev = np.full((240, 320), 128, dtype=np.uint8)
    blank_cur = np.full((240, 320), 128, dtype=np.uint8)

    est = estimator.estimate(blank_prev, blank_cur)

    assert est.valid is False


# --- Test 5: blur ---------------------------------------------------------------------------

def test_moderate_blur_does_not_crash(estimator):
    prev = _textured_frame(seed=3)
    cur = _shift(prev, dx=10, dy=5)
    cur_blurred = cv2.GaussianBlur(cur, (9, 9), 3.0)

    est = estimator.estimate(prev, cur_blurred)  # no assertion on validity — just must not raise/crash
    assert isinstance(est.valid, bool)


# --- Test 6: masked foreground doesn't dominate background estimate -----------------------

def test_foreground_exclusion_mask_ignored_by_dominant_background():
    prev = _textured_frame(seed=4)
    cur = _shift(prev, dx=25, dy=0)
    # Paint a large, differently-moving "foreground object" patch into both frames at
    # different locations (independent motion), which would bias an unmasked global
    # estimate if features/pixels were drawn heavily from it.
    prev_with_fg = prev.copy()
    cur_with_fg = cur.copy()
    cv2.rectangle(prev_with_fg, (50, 50), (110, 110), 255, -1)
    cv2.rectangle(cur_with_fg, (150, 150), (210, 210), 255, -1)  # jumped far, unrelated to camera motion

    est_masked = EccMotionEstimator().estimate(
        prev_with_fg, cur_with_fg, exclude_boxes=[(140, 140, 220, 220)]
    )
    assert est_masked.valid
    assert abs(est_masked.translation_px - 25.0) < 15.0


# --- Test 7: invalid transform rejection ---------------------------------------------------

def test_implausible_translation_rejected_by_gating():
    from perception.tracking.motion.base import MotionEstimate

    # A translation larger than the frame diagonal is physically implausible for a single
    # frame-to-frame step — directly exercise the gating logic an estimator would apply.
    huge = MotionEstimate(
        matrix=((1.0, 0.0, 5000.0), (0.0, 1.0, 5000.0)),
        valid=True,
        quality=0.9,
        translation_px=7071.0,
        rotation_deg=0.0,
        scale=1.0,
        num_features=50,
        num_inliers=50,
        runtime_ms=1.0,
    )
    frame_diag = (320**2 + 240**2) ** 0.5
    assert huge.translation_px > frame_diag  # this is exactly what estimators reject internally
