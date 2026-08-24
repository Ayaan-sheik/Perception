"""Constant-velocity Kalman filter for a single 2D bounding box.

State vector (8-dim): [cx, cy, w, h, vcx, vcy, vw, vh] — box center, width, height, and
their per-frame velocities. Measurement (4-dim): [cx, cy, w, h].

Uses (cx, cy, w, h) directly rather than the (cx, cy, aspect_ratio, h) parameterization
some SORT/ByteTrack reference implementations use — functionally equivalent for our rigid,
simple-shaped targets, and avoids a division (aspect_ratio = w/h) blowing up on a
degenerate near-zero-height box.

Deliberately dependency-free (plain numpy) rather than pulling in `filterpy` — this is a
small, fixed-size linear KF, not worth a dependency for.
"""

import numpy as np


class BoxKalmanFilter:
    def __init__(self, xyxy: tuple[float, float, float, float]):
        x1, y1, x2, y2 = xyxy
        cx, cy, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1

        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Process/measurement noise: fixed, sane defaults (not tuned per-class) — position
        # trusted more than velocity, matching standard SORT/ByteTrack KF setups.
        self._F = np.eye(8)
        for i in range(4):
            self._F[i, i + 4] = 1.0  # position += velocity * dt(=1 frame)

        self._H = np.zeros((4, 8))
        for i in range(4):
            self._H[i, i] = 1.0

        self.P = np.eye(8) * 10.0
        self.P[4:, 4:] *= 100.0  # high initial velocity uncertainty (no prior motion info)

        self._Q = np.eye(8)
        self._Q[:4, :4] *= 1.0
        self._Q[4:, 4:] *= 0.01  # velocities assumed to change slowly frame-to-frame

        self._R = np.eye(4) * 1.0  # measurement (detector bbox) noise

    def predict(self, dt: float = 1.0) -> None:
        """dt: elapsed time (in "frames", i.e. multiples of the original 1-update()-per-
        frame assumption) since the last predict()/update(). Default 1.0 reproduces the
        exact original fixed-one-frame-per-call behavior (Phase 2) — callers that don't
        pass real timestamps (offline tests, any caller not tracking wall-clock time) are
        unaffected. Phase 3.5 Task 3.5.11: ByteTracker derives dt from consecutive
        Detection timestamps when available (see byte_tracker.py), so a dropped frame or a
        variable-rate stream predicts the correct real elapsed motion instead of always
        stepping by one nominal frame."""
        F = self._F.copy()
        for i in range(4):
            F[i, i + 4] = dt
        Q = self._Q * max(dt, 1e-6)  # process noise accumulates with elapsed time, not per-call

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        # A box can't have negative/zero size — clamp after predicting forward.
        self.state[2] = max(self.state[2], 1e-3)
        self.state[3] = max(self.state[3], 1e-3)

    def update(self, xyxy: tuple[float, float, float, float]) -> None:
        x1, y1, x2, y2 = xyxy
        z = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], dtype=np.float64)

        y = z - self._H @ self.state
        S = self._H @ self.P @ self._H.T + self._R
        K = self.P @ self._H.T @ np.linalg.inv(S)

        self.state = self.state + K @ y
        self.P = (np.eye(8) - K @ self._H) @ self.P

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.state[:4]
        return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)

    def apply_motion_compensation(self, matrix) -> None:
        """Warp the predicted box by a global camera-motion affine `matrix`
        (((a,b,tx),(c,d,ty)), previous frame -> current frame — see
        perception.tracking.motion.base.MotionEstimate) — Task 3.5.8. Called after
        predict(), before this frame's IoU association, so a track whose object is roughly
        static relative to the background survives a camera pan that would otherwise move
        its box out from under the Kalman filter's own constant-velocity prediction.

        Only called by the caller when the caller has already checked the estimate is
        valid (see ByteTracker.update) — this method does not itself validate `matrix`."""
        cx, cy, w, h = self.state[:4]
        (a, b, tx), (c, d, ty) = matrix
        new_cx = a * cx + b * cy + tx
        new_cy = c * cx + d * cy + ty
        scale = ((a * a + c * c) ** 0.5 + (b * b + d * d) ** 0.5) / 2.0
        self.state[0] = new_cx
        self.state[1] = new_cy
        self.state[2] = max(w * scale, 1e-3)
        self.state[3] = max(h * scale, 1e-3)
