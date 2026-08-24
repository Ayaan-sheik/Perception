"""Non-ROS target-state types. No rclpy, no ultralytics, no tracker-library imports —
mirrors perception/common/types.py's Detection and perception/tracking/types.py's Track.

Detection vs Track vs Target (Phase 3 architectural distinction — see repo README):

    Detection: one class/confidence/bbox observation in a single frame. No identity at all.
    Track:     a short-term image-plane association across a *few* frames, produced by
               perception/tracking/ (ByteTrack). A track_id can appear, vanish, and be
               replaced by a new track_id for the same physical object after only a couple
               of missed frames — see perception/tracking/types.py:TrackState and this
               repo's measured real-footage track fragmentation (mean track length ~1.33
               frames on videos/robosub_test_holdout.mp4).
    Target:    a temporally *validated* perception-level object, produced by this module's
               TargetStateManager from a stream of Track observations over time. A Target
               only exists because a track_id was observed persistently enough (see
               TargetState below) — a single-frame track is never, by itself, a target.

A CONFIRMED Target is a perception-confidence concept ("this is a real, persistently
observed thing"), not a mission concept — it is NOT the same as a future mission-planner
`LOCKED` state ("the mission planner intentionally selected this specific target"). LOCKED
does not exist yet and is out of scope for this phase.
"""

from dataclasses import dataclass
from enum import Enum


class TargetState(Enum):
    """Target lifecycle. See perception/targets/state_manager.py for the exact transition
    rules and timeouts.

    CANDIDATE: a track_id has been observed at least once but has not yet accumulated
        enough persistent, confident observations to be trusted. Most CANDIDATEs never
        become CONFIRMED — expected and correct behavior for filtering one-frame false
        positives, not a bug.
    CONFIRMED: temporal + confidence evidence was strong enough (see
        TargetStateManager's confirmation rule) that downstream autonomy should treat this
        as a real, currently-tracked object.
    LOST: was CONFIRMED, but its source track has not been observed for longer than
        `lost_timeout_sec`. Still retained/published (so downstream code can distinguish
        "existed recently, currently not visible" from "never existed") until
        `lost_retention_sec` after that, at which point it is removed entirely.
    """

    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    LOST = "LOST"


@dataclass
class Target:
    target_id: int
    """State-manager-assigned identity, independent of `source_track_id`. For Phase 3 the
    two are 1:1 for the lifetime of a given internal record (see state_manager.py's Task
    3.3 docstring) — a target's identity never survives a `source_track_id` change. This
    field exists as a distinct concept anyway so a later phase can implement principled
    cross-track reassociation (appearance/3D) without changing the public Target shape."""

    source_track_id: int
    """The tracker identity (perception.tracking.types.Track.track_id) this target's most
    recent observation came from."""

    class_name: str

    state: TargetState

    bbox_xyxy: tuple[float, float, float, float]
    """Latest observed bbox, pixel space, (x1, y1, x2, y2). Not smoothed (see Task 3.12 —
    bbox smoothing was evaluated and not added; the tracker's own Kalman estimate is
    already the smoothing applied upstream)."""

    confidence: float
    """Detector confidence of the most recent observation matched to this target — raw,
    unsmoothed, mirrors Track.confidence."""

    smoothed_confidence: float
    """EMA of `confidence` over this target's observation history — see
    TargetStateManager's `confidence_ema_alpha`. Distinct field from `confidence` by
    design (Task 3.10): never conflate the two."""

    first_seen: float
    """Timestamp (source-message clock, seconds) of this target's first observation."""

    last_seen: float
    """Timestamp of the most recent observation matched to this target."""

    observation_count: int
    """Total number of observations (hits) ever matched to this target."""

    consecutive_hits: int
    """Observations matched on consecutive update() calls, reset to 0 on any miss."""

    consecutive_misses: int
    """update() calls since the last matched observation, reset to 0 on any hit."""
