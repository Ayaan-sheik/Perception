"""Global camera-motion compensation (GMC) — Phase 3.5. See base.py for the interface and
ecc.py's module docstring for why ECC was selected over sparse LK/ORB/phase correlation.
"""

from perception.tracking.motion.base import MotionEstimate, MotionEstimator


def build_motion_estimator(name: str) -> MotionEstimator:
    if name == "ecc":
        from perception.tracking.motion.ecc import EccMotionEstimator

        return EccMotionEstimator()
    if name == "sparse_lk":
        from perception.tracking.motion.sparse_lk import SparseLkMotionEstimator

        return SparseLkMotionEstimator()
    raise ValueError(f"unknown motion estimator {name!r}")


def transform_bbox(bbox_xyxy, matrix):
    """Apply a 2x3 affine `matrix` (((a,b,tx),(c,d,ty))) to an axis-aligned bbox by
    transforming all four corners and reconstructing an axis-aligned box from their extent
    (Task 3.5.8) — correct for rotation/scale, not just a naive `+dx,+dy` shift."""
    (a, b, tx), (c, d, ty) = matrix
    x1, y1, x2, y2 = bbox_xyxy
    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    xs, ys = [], []
    for x, y in corners:
        xs.append(a * x + b * y + tx)
        ys.append(c * x + d * y + ty)
    return (min(xs), min(ys), max(xs), max(ys))


__all__ = ["MotionEstimate", "MotionEstimator", "build_motion_estimator", "transform_bbox"]
