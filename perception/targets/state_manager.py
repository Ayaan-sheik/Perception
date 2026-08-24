"""Public, ROS-agnostic target-state manager: Track[] -> Target[].

    targets = manager.update(tracks, timestamp)

No rclpy, no ultralytics, no video/file I/O, no tracking algorithm — operates purely on
perception.tracking.types.Track objects (whatever produced them: MultiObjectTracker, a test
fixture). This is the module ros2/perception_node/perception_node/target_state_node.py's ROS
wrapper AND tests should go through, mirroring perception/tracking/multi_object_tracker.py's
existing rule against duplicating logic inside a ROS callback.

Identity policy (Task 3.3): a Target's lifecycle is keyed 1:1 to a `source_track_id`. A
tracker track_id is NOT a permanent world-object identity (Phase 2 measured heavy real-video
track fragmentation — mean track length ~1.33 frames on the current test footage), and this
manager does NOT attempt to reassociate a Target across a track_id change: if track 7 is
replaced by track 15 for what is visually the same physical object, this manager creates a
brand-new Target under a new target_id for track 15 rather than guessing they're the same
object. This is deliberate (Task 3.19): merging across track_ids would need appearance or 3D
information this phase does not have, and any similarity-based heuristic (nearest-bbox,
same-class-nearby) would be exactly the kind of "make metrics look better" cross-track
merging Phase 3 is explicitly told not to do. A later phase with ReID/3D can revisit this.

The one exception is a *recurrence* of the same track_id: if a LOST target's source track_id
reappears (e.g. ByteTrack itself re-matched it within its own track_buffer) before this
target's lost_retention_sec elapses, that is not a cross-track reassociation at all — it is
the same tracker identity continuing — so the existing Target is restored to CONFIRMED rather
than treated as a new object.

Timing (Task 3.5): all transitions are driven by the `timestamp` passed to update(), not by
call count/frame count. Track/target retention is explicitly NOT scaled by an assumed frame
rate — see Phase 2's track_buffer for the mistake this deliberately avoids repeating. Callers
must pass monotonically non-decreasing timestamps (source-message clock; see
target_state_node.py for how a completely-stopped upstream stream is still aged using the
ROS node clock instead).
"""

import itertools

from perception.targets.types import Target, TargetState
from perception.tracking.types import Track


class TargetStateManager:
    def __init__(
        self,
        min_observations: int = 3,
        confirmation_window_sec: float = 0.75,
        min_confidence: float = 0.3,
        candidate_timeout_sec: float = 0.75,
        lost_timeout_sec: float = 1.0,
        lost_retention_sec: float = 2.0,
        confidence_ema_alpha: float = 0.3,
    ):
        """Defaults chosen for the current 10 FPS real test footage (nominal ~0.1s/frame,
        but Phase 2's tracker throughput is variable — see module docstring), not swept/
        tuned to make real-footage confirmation counts look good (Task 3.23):

        - min_observations=3, confirmation_window_sec=0.75s: ~3 observations at up to
          roughly one every 0.25s — several times looser than the nominal 0.1s/frame
          spacing, to tolerate the variable processed-output rate without hardcoding a
          frame count.
        - min_confidence=0.3: comfortably above the detector's 0.1 low-confidence
          publishing floor (perception_node/detector_node.py) — a target should not
          confirm on detections only the tracker's low-confidence recovery pass considered
          worth keeping.
        - candidate_timeout_sec=0.75s: an unconfirmed target that hasn't been re-observed
          in this long is very unlikely to still be the same object; matches the
          confirmation window so "can no longer possibly confirm" and "expire" roughly
          coincide.
        - lost_timeout_sec=1.0s: tolerates a handful of missed frames (occlusion, a
          confidence dip) without downgrading a real CONFIRMED target.
        - lost_retention_sec=2.0s: how long a LOST target stays visible to downstream
          consumers before being removed outright.
        - confidence_ema_alpha=0.3: moderate smoothing, more weight on recent observations
          than history.
        """
        self._min_observations = min_observations
        self._confirmation_window_sec = confirmation_window_sec
        self._min_confidence = min_confidence
        self._candidate_timeout_sec = candidate_timeout_sec
        self._lost_timeout_sec = lost_timeout_sec
        self._lost_retention_sec = lost_retention_sec
        self._confidence_ema_alpha = confidence_ema_alpha

        self._next_target_id = itertools.count(1)
        self._targets: dict[int, Target] = {}  # keyed by source_track_id

    def update(self, tracks: list[Track], timestamp: float) -> list[Target]:
        """Advance all target state by one observation step. `tracks` may be empty (Task
        3.16) — existing targets are still aged/expired/transitioned using `timestamp`."""
        observed_track_ids = set()
        for track in tracks:
            observed_track_ids.add(track.track_id)
            self._observe(track, timestamp)

        for track_id, target in self._targets.items():
            if track_id not in observed_track_ids:
                target.consecutive_hits = 0
                target.consecutive_misses += 1

        self._age(timestamp)

        return [
            Target(
                target_id=t.target_id,
                source_track_id=t.source_track_id,
                class_name=t.class_name,
                state=t.state,
                bbox_xyxy=t.bbox_xyxy,
                confidence=t.confidence,
                smoothed_confidence=t.smoothed_confidence,
                first_seen=t.first_seen,
                last_seen=t.last_seen,
                observation_count=t.observation_count,
                consecutive_hits=t.consecutive_hits,
                consecutive_misses=t.consecutive_misses,
            )
            for t in self._targets.values()
        ]

    def _observe(self, track: Track, timestamp: float) -> None:
        existing = self._targets.get(track.track_id)

        if existing is not None and existing.class_name != track.class_name:
            # Invariant violation (Task 3.11): a track_id is class-scoped by construction
            # upstream (MultiObjectTracker runs one ByteTracker per class_id), so this
            # should never actually happen. Reject the conflicting observation rather than
            # relabeling or fabricating a merge — it counts as a miss for the existing
            # target this update() call, same as if the track hadn't been observed at all.
            existing.consecutive_misses += 1
            existing.consecutive_hits = 0
            return

        if existing is None:
            existing = Target(
                target_id=next(self._next_target_id),
                source_track_id=track.track_id,
                class_name=track.class_name,
                state=TargetState.CANDIDATE,
                bbox_xyxy=track.bbox_xyxy,
                confidence=track.confidence,
                smoothed_confidence=track.confidence,
                first_seen=timestamp,
                last_seen=timestamp,
                observation_count=1,
                consecutive_hits=1,
                consecutive_misses=0,
            )
            self._targets[track.track_id] = existing
        else:
            existing.bbox_xyxy = track.bbox_xyxy
            existing.confidence = track.confidence
            existing.smoothed_confidence = (
                self._confidence_ema_alpha * track.confidence
                + (1.0 - self._confidence_ema_alpha) * existing.smoothed_confidence
            )
            existing.last_seen = timestamp
            existing.observation_count += 1
            existing.consecutive_hits += 1
            existing.consecutive_misses = 0

        if existing.state == TargetState.CANDIDATE:
            within_window = (timestamp - existing.first_seen) <= self._confirmation_window_sec
            enough_observations = existing.observation_count >= self._min_observations
            confident_enough = existing.smoothed_confidence >= self._min_confidence
            if within_window and enough_observations and confident_enough:
                existing.state = TargetState.CONFIRMED
        elif existing.state == TargetState.LOST:
            # Same source_track_id recurring — see module docstring's "one exception".
            existing.state = TargetState.CONFIRMED

    def _age(self, timestamp: float) -> None:
        to_remove = []
        for track_id, target in self._targets.items():
            elapsed_since_seen = timestamp - target.last_seen

            if target.state == TargetState.CANDIDATE:
                if elapsed_since_seen > self._candidate_timeout_sec:
                    # Task 3.9: silent expiry, never emit a LOST target for an unconfirmed
                    # candidate.
                    to_remove.append(track_id)
            elif target.state == TargetState.CONFIRMED:
                if elapsed_since_seen > self._lost_timeout_sec:
                    target.state = TargetState.LOST
            elif target.state == TargetState.LOST:
                if elapsed_since_seen > self._lost_timeout_sec + self._lost_retention_sec:
                    to_remove.append(track_id)

        for track_id in to_remove:
            del self._targets[track_id]
