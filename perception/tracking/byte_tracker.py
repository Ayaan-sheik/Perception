"""Single-class ByteTrack implementation (Zhang et al., 2022 — "ByteTrack: Multi-Object
Tracking by Associating Every Detection Box"), simplified: new tracks activate immediately
rather than requiring a one-frame confirmation (see the class docstring on ByteTracker for
why — this is a deliberate, documented simplification, not an oversight).

Deliberately single-class: perception/tracking/multi_object_tracker.py runs one
ByteTracker per class_id, so this module never has to reason about class compatibility —
a gate detection is never even considered as a candidate match for a buoy track, by
construction, not by a bolted-on class-equality check in the cost matrix.

Core idea (the actual reason ByteTrack was picked over SORT — see the Phase 2 design
note): most trackers only associate high-confidence detections, silently discarding
low-confidence ones as noise. ByteTrack keeps low-confidence detections around for a
*second* association pass against tracks that didn't find a high-confidence match — under
transient underwater contrast/occlusion, the true object is often still there at reduced
confidence, and recovering it there (same track_id) rather than only via a fresh detection
(new track_id) is exactly the failure mode this project cares about (Task 2.7).

No ReID, no appearance embedding — plain IoU + a constant-velocity Kalman filter. That is a
deliberate scope decision (see the Phase 2 design note), not an oversight.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.tracking.kalman import BoxKalmanFilter
from perception.tracking.types import TrackState


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy arrays -> (N,M) IoU matrix."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)

    a = a[:, None, :]  # (N,1,4)
    b = b[None, :, :]  # (1,M,4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h

    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter

    return np.where(union > 0, inter / union, 0.0)


def _greedy_iou_match(tracks_xyxy, dets_xyxy, thresh):
    """Hungarian (linear_sum_assignment) matching on an IoU cost matrix, thresholded.
    Returns (matches, unmatched_track_idx, unmatched_det_idx), all index lists into the
    input arrays."""
    if len(tracks_xyxy) == 0 or len(dets_xyxy) == 0:
        return [], list(range(len(tracks_xyxy))), list(range(len(dets_xyxy)))

    iou = iou_xyxy(np.asarray(tracks_xyxy), np.asarray(dets_xyxy))
    cost = 1.0 - iou
    row_idx, col_idx = linear_sum_assignment(cost)

    matches, unmatched_tracks, unmatched_dets = [], set(range(len(tracks_xyxy))), set(range(len(dets_xyxy)))
    for r, c in zip(row_idx, col_idx):
        if iou[r, c] >= thresh:
            matches.append((r, c))
            unmatched_tracks.discard(r)
            unmatched_dets.discard(c)
    return matches, sorted(unmatched_tracks), sorted(unmatched_dets)


class STrack:
    """Internal per-track state. Not exposed outside perception/tracking/ — ROS/tests see
    the plain perception.tracking.types.Track dataclass instead (see multi_object_tracker.py)."""

    def __init__(self, track_id, xyxy, score, class_id, class_name):
        self.track_id = track_id
        self.class_id = class_id
        self.class_name = class_name
        self.kf = BoxKalmanFilter(xyxy)
        self.score = score
        self.state = TrackState.ACTIVE
        self.age = 0
        self.hits = 1
        self.time_since_update = 0
        self.last_timestamp = None  # set on creation/each match by ByteTracker.update, Task 3.5.11

    def predict(self, dt: float = 1.0):
        self.age += 1
        self.kf.predict(dt=dt)

    def compensate(self, matrix):
        """Apply a valid global-motion transform to this track's predicted box (Task 3.5.8)
        — called after predict(), before association, only when the caller has a valid
        MotionEstimate for this frame (see ByteTracker.update)."""
        self.kf.apply_motion_compensation(matrix)

    def update_matched(self, xyxy, score):
        """Called whenever this track (ACTIVE or TEMPORARILY_MISSED) is matched to a
        detection this frame — promotes/keeps it ACTIVE with the same track_id, which is
        precisely the "recovered from a temporary miss" behavior Task 2.7 wants."""
        self.kf.update(xyxy)
        self.score = score
        self.state = TrackState.ACTIVE
        self.hits += 1
        self.time_since_update = 0

    def mark_missed(self):
        if self.state == TrackState.ACTIVE:
            self.state = TrackState.TEMPORARILY_MISSED
        self.time_since_update += 1

    @property
    def xyxy(self):
        return self.kf.xyxy


class ByteTracker:
    """Single-class ByteTrack. Call update(dets) once per frame, where dets is a list of
    (xyxy_tuple, score, class_id, class_name) — class_id/class_name are carried through
    unchanged (this tracker never receives more than one class's detections at once, see
    module docstring) and are only used to stamp newly-created tracks.

    Simplification vs. the reference ByteTrack implementation: a brand-new track activates
    immediately (state=ACTIVE, reported the same frame it's created) instead of requiring a
    one-frame "unconfirmed" confirmation step. The reference algorithm's delayed activation
    exists to filter one-off false-positive detections before they become a reported track
    ID; we don't have labeled data to show that's a real problem for our 4 classes (gate/
    buoy/bins/torpedo_board, at test-set AP50 0.82-0.99 for 3 of them), and immediate
    activation matches the plan's own stated expectation (a track_id assigned from the
    first frame an object is seen, not the second). If false-positive-spawned tracks turn
    out to be a measured problem later, reintroducing a short confirmation delay is a small,
    self-contained change to this class alone.
    """

    def __init__(
        self,
        id_factory,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        match_thresh: float = 0.2,
        low_conf_match_thresh: float = 0.5,
        track_buffer: int = 30,
    ):
        """match_thresh/low_conf_match_thresh are MINIMUM required IoU to accept a match
        (i.e. matches with IoU below this are rejected) — NOT an IoU-distance threshold.
        This distinction matters: the reference ByteTrack paper's commonly-cited
        match_thresh=0.8 is an IoU-DISTANCE threshold (accept if 1-IoU <= 0.8, i.e. IoU >=
        0.2) — using 0.8 directly as a minimum IoU here (an earlier version of this file
        did) is a much stricter requirement than the paper intends, and was measured to
        cause near-total track-ID churn on real footage (see the Phase 2 design note: mean
        track length 1.18 frames on videos/robosub_test_holdout.mp4 at match_thresh=0.8
        misread as min-IoU). Defaults below (0.2 / 0.5) are chosen to match the paper's
        actual intended leniency under this repo's explicit minimum-IoU semantics.
        """
        self._next_id = id_factory  # shared itertools.count(...) from MultiObjectTracker
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.match_thresh = match_thresh
        self.low_conf_match_thresh = low_conf_match_thresh
        self.track_buffer = track_buffer

        self.active_tracks: list[STrack] = []  # ACTIVE state
        self.lost_tracks: list[STrack] = []  # TEMPORARILY_MISSED state

    def update(self, dets, timestamp: float | None = None, global_motion=None) -> list[STrack]:
        # Detections below track_low_thresh are discarded entirely — see Task 2.18 for the
        # detector-side conf_threshold this depends on (must publish below track_low_thresh
        # for the low-confidence recovery stage to have anything to work with).
        high = [d for d in dets if d[1] >= self.track_high_thresh]
        low = [d for d in dets if self.track_low_thresh <= d[1] < self.track_high_thresh]

        # Phase 3.5 GMC (Task 3.5.7-9): predict, then — only if the caller handed us a
        # valid estimate — warp every track's predicted box by the same global transform
        # before association. An invalid/absent estimate is a silent no-op fallback to
        # plain ByteTrack, never a crash or a garbage transform applied blindly.
        apply_gmc = global_motion is not None and global_motion.valid
        for t in self.active_tracks + self.lost_tracks:
            # Task 3.5.11: predict using real elapsed time since this track's last
            # update/creation, not a fixed one-frame step, when both timestamps are known.
            # Falls back to dt=1.0 (Phase 2's exact original behavior) if either timestamp
            # is missing (e.g. offline tests that don't pass timestamp) or non-positive
            # (e.g. out-of-order/duplicate timestamps) — never divides, never goes negative.
            dt = 1.0
            if timestamp is not None and t.last_timestamp is not None:
                measured = timestamp - t.last_timestamp
                if measured > 0:
                    dt = measured
            t.predict(dt=dt)
            if apply_gmc:
                t.compensate(global_motion.matrix)
            t.last_timestamp = timestamp

        # --- Stage 1: ACTIVE + TEMPORARILY_MISSED tracks vs high-confidence detections ---
        pool = self.active_tracks + self.lost_tracks
        pool_boxes = [t.xyxy for t in pool]
        high_boxes = [d[0] for d in high]
        matches, u_track, u_high = _greedy_iou_match(pool_boxes, high_boxes, self.match_thresh)

        for ti, di in matches:
            pool[ti].update_matched(high[di][0], high[di][1])

        remaining_pool = [pool[i] for i in u_track]

        # --- Stage 2: still-unmatched pool tracks vs low-confidence detections ---
        remaining_boxes = [t.xyxy for t in remaining_pool]
        low_boxes = [d[0] for d in low]
        matches2, _u_track2, _u_low = _greedy_iou_match(remaining_boxes, low_boxes, self.low_conf_match_thresh)

        matched2_idx = set()
        for ti, di in matches2:
            remaining_pool[ti].update_matched(low[di][0], low[di][1])
            matched2_idx.add(ti)

        still_unmatched_pool = [remaining_pool[i] for i in range(len(remaining_pool)) if i not in matched2_idx]
        for t in still_unmatched_pool:
            t.mark_missed()

        # --- New tracks from whatever high-confidence detections are still unmatched ---
        new_tracks = []
        for i in u_high:
            xyxy, score, class_id, class_name = high[i]
            new_track = STrack(next(self._next_id), xyxy, score, class_id, class_name)
            new_track.last_timestamp = timestamp
            new_tracks.append(new_track)

        # --- Re-partition pool by state, drop tracks over the buffer limit ---
        self.active_tracks = [t for t in pool if t.state == TrackState.ACTIVE] + new_tracks
        self.lost_tracks = [
            t for t in pool if t.state == TrackState.TEMPORARILY_MISSED and t.time_since_update <= self.track_buffer
        ]

        # Only ACTIVE tracks are reported — TEMPORARILY_MISSED is internal bookkeeping.
        return list(self.active_tracks)
