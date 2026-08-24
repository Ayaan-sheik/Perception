"""Non-ROS tracking types. No rclpy, no ultralytics, no tracker-library imports — reusable
by ROS adapters and tests alike, mirroring perception/common/types.py's Detection.
"""

from dataclasses import dataclass


class TrackState:
    """Track lifecycle states (Phase 2 temporal-identity lifecycle — NOT the Phase 3
    mission/perception-confidence state machine (CANDIDATE/CONFIRMED/LOCKED), which is a
    separate, later concern layered on top of tracks, not part of tracking itself).

    NEW: reserved for a future stricter mode (a one-frame confirmation gate before a new
        detection becomes a reported track) — the current ByteTracker activates new tracks
        immediately instead (see byte_tracker.ByteTracker's docstring for why), so no track
        is ever actually left in this state today; kept as a named value since Task 2.6
        calls for it explicitly and a later confirmation-gate change would use it.
    ACTIVE: matched this frame, including the frame a track was created on. Reported.
    TEMPORARILY_MISSED: an ACTIVE track that wasn't matched this frame. Not reported, but
        kept internally and eligible for re-matching (same track_id) for up to
        `track_buffer` frames before removal.
    REMOVED: dropped from internal state entirely. A later detection in roughly the same
        place starts a brand-new track with a new track_id — this is intentional (see
        Task 2.7 in the Phase 2 plan): identity is not preserved across an
        arbitrarily-long absence.
    """

    NEW = "NEW"
    ACTIVE = "ACTIVE"
    TEMPORARILY_MISSED = "TEMPORARILY_MISSED"
    REMOVED = "REMOVED"


@dataclass(frozen=True)
class Track:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    """Confidence of the detection last matched to this track — not a fabricated
    tracking-quality score. During TEMPORARILY_MISSED frames (not reported, see above)
    this value simply stops updating; it is never invented from Kalman covariance or
    similar, since the tracker doesn't genuinely expose that as a confidence."""

    bbox_xyxy: tuple[float, float, float, float]
    """(x1, y1, x2, y2), pixel space. The Kalman filter's current state estimate — on a
    matched frame this is close to the matched detection's box; it is never returned for
    an unmatched frame since unmatched tracks aren't reported (see TrackState)."""

    state: str
    age: int
    """Frames since this track was created (NEW or ACTIVE from creation), counting frames
    that were skipped while TEMPORARILY_MISSED."""

    hits: int
    """Number of frames this track was actually matched to a detection (NEW confirmation
    frame included)."""

    time_since_update: int
    """Frames since the last successful match. 0 on a reported (ACTIVE) track — tracks
    with time_since_update > 0 are TEMPORARILY_MISSED and not reported by
    MultiObjectTracker.update(), but the field is kept on the dataclass for tests/debugging
    that inspect internal tracker state directly."""

    timestamp: float | None = None
