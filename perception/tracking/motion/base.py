"""Global camera-motion compensation (GMC) abstraction — Phase 3.5.

Non-ROS, non-YOLO: this package only ever sees two grayscale frames (and optionally a list
of detection boxes to exclude from background motion estimation, Task 3.5.4). It never
loads a model or talks to rclpy — the same separation `perception/tracking/` already keeps
from `perception/detection/` and ROS (see multi_object_tracker.py's module docstring).

This is background/global image motion for improving 2D track association only — NOT the
future bottom-camera navigation optical-flow phase (metric vehicle velocity). See the Phase
3.5 plan's "Important distinction" section; do not conflate the two.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionEstimate:
    """Estimated frame-to-frame global transform, previous frame -> current frame, as a 2x3
    affine matrix `matrix` (translation + rotation + uniform scale — see
    perception.tracking.motion.ecc.affine_from_params for the layout), plus validity/quality
    diagnostics (Task 3.5.10).

    `valid=False` means the caller MUST NOT use `matrix` — it may be identity, None-ish, or
    otherwise meaningless; always fall back to uncompensated association (Task 3.5.9)."""

    matrix: tuple  # ((a, b, tx), (c, d, ty)) — 2x3 affine, row-major
    valid: bool
    quality: float
    """Method-specific quality signal in [0, 1] (e.g. ECC correlation coefficient, or RANSAC
    inlier ratio for feature-based methods) — not comparable across methods."""

    translation_px: float
    rotation_deg: float
    scale: float
    num_features: int
    num_inliers: int
    runtime_ms: float

    @staticmethod
    def invalid(runtime_ms: float = 0.0) -> "MotionEstimate":
        return MotionEstimate(
            matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            valid=False,
            quality=0.0,
            translation_px=0.0,
            rotation_deg=0.0,
            scale=1.0,
            num_features=0,
            num_inliers=0,
            runtime_ms=runtime_ms,
        )


class MotionEstimator:
    """Interface: estimate(prev_gray, gray, exclude_boxes=None) -> MotionEstimate.

    prev_gray/gray: single-channel (grayscale) uint8 numpy arrays, same shape, consecutive
    frames in the same coordinate system as the detections/tracks being compensated.

    exclude_boxes: optional list of (x1,y1,x2,y2) detection boxes (current-frame pixel
    coords) to exclude from background feature/pixel selection (Task 3.5.4) — foreground
    objects may move independently of the camera and would bias a global estimate.
    Implementations that don't support masking may ignore this argument.
    """

    def estimate(self, prev_gray, gray, exclude_boxes=None) -> MotionEstimate:
        raise NotImplementedError
