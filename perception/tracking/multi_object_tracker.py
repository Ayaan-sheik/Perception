"""Public, ROS-agnostic multi-object tracker: Detection[] -> Track[].

    tracks = tracker.update(detections, timestamp)

No rclpy, no ultralytics, no video/file I/O — operates purely on
perception.common.types.Detection objects (whatever produced them: YoloDetector, a test
fixture, a synthetic stress-test stream). This is the module perception/detection/
yolo_detector.py's ROS wrapper AND scripts/-level tooling AND tests should all go through,
mirroring the existing rule against duplicated inference implementations, extended to
tracking.

Class-aware by construction (Task 2.5): one perception.tracking.byte_tracker.ByteTracker
instance per class_id, so a gate detection is never even compared against a buoy track —
there is no cost matrix or class-equality check to get wrong, because the two classes'
association problems are entirely separate.
"""

import itertools
from collections import defaultdict

from perception.common.types import Detection
from perception.tracking.byte_tracker import ByteTracker, STrack
from perception.tracking.types import Track


class MultiObjectTracker:
    def __init__(
        self,
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        match_thresh: float = 0.2,
        low_conf_match_thresh: float = 0.5,
        track_buffer: int = 30,
    ):
        """See perception/tracking/byte_tracker.py's ByteTracker for what each threshold
        does — in particular, match_thresh/low_conf_match_thresh are MINIMUM required IoU
        here, not an IoU-distance threshold, and the defaults are chosen accordingly (not
        swept/tuned against our specific classes beyond the single real-video measurement
        documented in the Phase 2 design note)."""
        self._track_high_thresh = track_high_thresh
        self._track_low_thresh = track_low_thresh
        self._match_thresh = match_thresh
        self._low_conf_match_thresh = low_conf_match_thresh
        self._track_buffer = track_buffer

        self._next_id = itertools.count(1)  # shared across all per-class trackers
        self._trackers_by_class: dict[int, ByteTracker] = {}

    def _tracker_for_class(self, class_id: int) -> ByteTracker:
        tracker = self._trackers_by_class.get(class_id)
        if tracker is None:
            tracker = ByteTracker(
                id_factory=self._next_id,
                track_high_thresh=self._track_high_thresh,
                track_low_thresh=self._track_low_thresh,
                match_thresh=self._match_thresh,
                low_conf_match_thresh=self._low_conf_match_thresh,
                track_buffer=self._track_buffer,
            )
            self._trackers_by_class[class_id] = tracker
        return tracker

    def update(
        self,
        detections: list[Detection],
        timestamp: float | None = None,
        global_motion=None,
    ) -> list[Track]:
        """global_motion: optional perception.tracking.motion.base.MotionEstimate for the
        prev-frame -> this-frame transform (Phase 3.5, Task 3.5.7). Omitted or invalid
        (`global_motion.valid is False`) is a no-op — behaves exactly like Phase 2/3's plain
        ByteTrack. This class stays image-free either way: it only ever receives the
        already-computed transform, never a frame (see perception/tracking/motion/'s module
        docstring for why that responsibility lives outside the tracking core)."""
        by_class = defaultdict(list)
        for det in detections:
            by_class[det.class_id].append(
                (det.bbox_xyxy, det.confidence, det.class_id, det.class_name)
            )

        # Every class with a tracker already running must still be updated (with an empty
        # detection list if nothing was seen this frame) so its existing tracks age/expire
        # correctly — Task 2.8's "empty frame: not crash, correctly age/loss-manage tracks".
        classes_to_update = set(by_class) | set(self._trackers_by_class)

        tracks: list[Track] = []
        for class_id in classes_to_update:
            tracker = self._tracker_for_class(class_id)
            stracks = tracker.update(by_class.get(class_id, []), timestamp=timestamp, global_motion=global_motion)
            tracks.extend(_to_track(st, timestamp) for st in stracks)
        return tracks


def _to_track(st: STrack, timestamp: float | None) -> Track:
    return Track(
        track_id=st.track_id,
        class_id=st.class_id,
        class_name=st.class_name,
        confidence=st.score,
        bbox_xyxy=st.xyxy,
        state=st.state,
        age=st.age,
        hits=st.hits,
        time_since_update=st.time_since_update,
        timestamp=timestamp,
    )
