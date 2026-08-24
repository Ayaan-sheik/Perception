"""Sparse Lucas-Kanade motion estimator — one of the methods evaluated in Task 3.5.3.
Kept as an alternate implementation behind the same MotionEstimator interface (not the
default: measured 37% valid-frame rate on the real holdout footage vs. ECC's 94%, see
reports/camera_motion_analysis.md), for footage where discrete features are more reliable
than this project's turbid/low-texture test video (e.g. clearer water, more texture).
"""

import time

import cv2
import numpy as np

from perception.tracking.motion.base import MotionEstimate, MotionEstimator

_MIN_INLIER_RATIO = 0.2
_MIN_FEATURES = 10


class SparseLkMotionEstimator(MotionEstimator):
    def __init__(self, max_corners=200, min_inlier_ratio=_MIN_INLIER_RATIO):
        self._max_corners = max_corners
        self._min_inlier_ratio = min_inlier_ratio

    def estimate(self, prev_gray, gray, exclude_boxes=None) -> MotionEstimate:
        t0 = time.perf_counter()
        full_h, full_w = prev_gray.shape[:2]
        frame_diag = (full_w ** 2 + full_h ** 2) ** 0.5

        mask = None
        if exclude_boxes:
            mask = np.full(prev_gray.shape[:2], 255, dtype=np.uint8)
            for x1, y1, x2, y2 in exclude_boxes:
                x1, y1 = max(0, int(x1)), max(0, int(y1))
                x2, y2 = min(full_w, int(x2)), min(full_h, int(y2))
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0
            if mask.sum() < 0.1 * mask.size * 255:
                mask = None

        feats = cv2.goodFeaturesToTrack(prev_gray, maxCorners=self._max_corners, qualityLevel=0.01, minDistance=7, mask=mask)
        if feats is None or len(feats) < _MIN_FEATURES:
            return MotionEstimate.invalid((time.perf_counter() - t0) * 1000.0)

        next_pts, status, _err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, feats, None)
        if next_pts is None:
            return MotionEstimate.invalid((time.perf_counter() - t0) * 1000.0)

        status = status.reshape(-1).astype(bool)
        prev_pts, next_pts = feats[status], next_pts[status]
        n_matched = len(prev_pts)
        if n_matched < _MIN_FEATURES:
            return MotionEstimate.invalid((time.perf_counter() - t0) * 1000.0)

        M, inliers = cv2.estimateAffinePartial2D(prev_pts, next_pts, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        runtime_ms = (time.perf_counter() - t0) * 1000.0
        if M is None:
            return MotionEstimate.invalid(runtime_ms)

        n_inliers = int(inliers.sum()) if inliers is not None else 0
        ratio = n_inliers / n_matched if n_matched else 0.0

        dx, dy = float(M[0, 2]), float(M[1, 2])
        a, b, c, d = float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1])
        translation = (dx ** 2 + dy ** 2) ** 0.5
        rotation_deg = float(np.degrees(np.arctan2(c, a)))
        scale = ((a * a + c * c) ** 0.5 + (b * b + d * d) ** 0.5) / 2.0

        valid = ratio >= self._min_inlier_ratio and np.isfinite(translation) and translation <= frame_diag

        if not valid:
            return MotionEstimate.invalid(runtime_ms)

        return MotionEstimate(
            matrix=((a, b, dx), (c, d, dy)),
            valid=True,
            quality=ratio,
            translation_px=translation,
            rotation_deg=rotation_deg,
            scale=scale,
            num_features=n_matched,
            num_inliers=n_inliers,
            runtime_ms=runtime_ms,
        )
