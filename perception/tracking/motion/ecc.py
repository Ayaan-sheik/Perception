"""ECC (Enhanced Correlation Coefficient) image-alignment motion estimator — selected in
Task 3.5.3 after quantitatively comparing sparse LK, ORB, ECC, and phase correlation on the
real holdout footage (see reports/camera_motion_analysis.md / tracker_robustness_report.md):
ECC produced a plausible estimate on 93.9% of frame pairs vs. 20-42% for the feature-based
and phase-correlation alternatives, at comparable latency (~5ms mean on this machine's CPU).
Feature-based methods likely struggle here because much of this footage is low-texture/
turbid, which starves goodFeaturesToTrack/ORB of correspondences; ECC's direct pixel-
intensity alignment doesn't depend on discrete feature detection succeeding.

Solves for a Euclidean transform (translation + rotation, no independent scale) at reduced
resolution for speed, then rescales translation back to full-resolution pixel units.
"""

import time

import cv2
import numpy as np

from perception.tracking.motion.base import MotionEstimate, MotionEstimator

_DOWNSCALE_SIZE = (160, 120)  # matches Task 3.5.3's comparison script — cheap, sufficient for global motion
_MIN_CORRELATION = 0.3  # ECC correlation coefficient below this: alignment did not converge meaningfully
_MAX_ROTATION_DEG = 45.0  # implausible for frame-to-frame camera motion on this footage; reject as garbage


class EccMotionEstimator(MotionEstimator):
    def __init__(
        self,
        downscale_size=_DOWNSCALE_SIZE,
        min_correlation=_MIN_CORRELATION,
        max_rotation_deg=_MAX_ROTATION_DEG,
        max_iterations=100,
        eps=1e-6,
    ):
        self._downscale_size = downscale_size
        self._min_correlation = min_correlation
        self._max_rotation_deg = max_rotation_deg
        self._criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, max_iterations, eps)

    def estimate(self, prev_gray, gray, exclude_boxes=None) -> MotionEstimate:
        t0 = time.perf_counter()

        full_h, full_w = prev_gray.shape[:2]
        frame_diag = (full_w ** 2 + full_h ** 2) ** 0.5
        dsize = self._downscale_size
        scale_x = full_w / dsize[0]
        scale_y = full_h / dsize[1]

        small_prev = cv2.resize(prev_gray, dsize).astype(np.float32) / 255.0
        small_cur = cv2.resize(gray, dsize).astype(np.float32) / 255.0

        mask = None
        if exclude_boxes:
            # Background-only estimation (Task 3.5.4): zero out detected foreground regions
            # in the template mask so ECC's correlation objective ignores them. Mask is
            # defined on the template (previous frame) per OpenCV's findTransformECC.
            mask = np.ones(dsize[::-1], dtype=np.uint8)  # (h, w)
            for x1, y1, x2, y2 in exclude_boxes:
                sx1, sy1 = int(x1 / scale_x), int(y1 / scale_y)
                sx2, sy2 = int(x2 / scale_x), int(y2 / scale_y)
                sx1, sy1 = max(0, sx1), max(0, sy1)
                sx2, sy2 = min(dsize[0], sx2), min(dsize[1], sy2)
                if sx2 > sx1 and sy2 > sy1:
                    mask[sy1:sy2, sx1:sx2] = 0
            if mask.sum() < 0.1 * mask.size:
                # Masking away almost everything leaves too little background to align on —
                # fall back to unmasked rather than estimate off noise.
                mask = None

        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(
                small_prev, small_cur, warp, cv2.MOTION_EUCLIDEAN, self._criteria, mask, 5
            )
        except cv2.error:
            return MotionEstimate.invalid((time.perf_counter() - t0) * 1000.0)

        runtime_ms = (time.perf_counter() - t0) * 1000.0

        dx, dy = float(warp[0, 2]) * scale_x, float(warp[1, 2]) * scale_y
        rotation_deg = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
        translation = float((dx ** 2 + dy ** 2) ** 0.5)

        valid = (
            np.isfinite(cc)
            and cc >= self._min_correlation
            and np.isfinite(translation)
            and translation <= frame_diag
            and abs(rotation_deg) <= self._max_rotation_deg
        )

        if not valid:
            return MotionEstimate.invalid(runtime_ms)

        return MotionEstimate(
            matrix=(
                (float(warp[0, 0]), float(warp[0, 1]), dx),
                (float(warp[1, 0]), float(warp[1, 1]), dy),
            ),
            valid=True,
            quality=float(cc),
            translation_px=translation,
            rotation_deg=rotation_deg,
            scale=1.0,
            num_features=0,
            num_inliers=0,
            runtime_ms=runtime_ms,
        )
