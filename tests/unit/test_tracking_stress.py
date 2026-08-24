"""Task 2.17 — deterministic synthetic Detection[] streams with scripted detector misses,
independent of any real YOLO output. Complements tests/unit/test_tracking.py's scenario
tests with an explicit, exact frame-by-frame miss pattern.
"""

from perception.common.types import Detection
from perception.tracking.multi_object_tracker import MultiObjectTracker


def _det(xyxy, conf=0.9):
    return Detection(class_id=0, class_name="gate", confidence=conf, bbox_xyxy=xyxy)


def test_scripted_miss_pattern_recovers_same_id():
    """frame 1 detection / frame 2 detection / frame 3 detection / frame 4 missing /
    frame 5 missing / frame 6 detection -> same track_id throughout."""
    box = (100.0, 100.0, 160.0, 140.0)
    script = [True, True, True, False, False, True]

    tracker = MultiObjectTracker(track_buffer=30)
    ids = []
    for present in script:
        tracks = tracker.update([_det(box)] if present else [])
        ids.append(tracks[0].track_id if tracks else None)

    assert ids[0] == ids[1] == ids[2], f"expected stable id across frames 1-3, got {ids[:3]}"
    assert ids[3] is None and ids[4] is None, "missed frames must report no tracks, not a stale one"
    assert ids[5] == ids[0], f"expected recovery to the same id after a 2-frame gap, got {ids}"


def test_scripted_alternating_misses_within_buffer():
    """A choppier, still-recoverable pattern: detect, miss, detect, miss, detect..."""
    box = (200.0, 50.0, 260.0, 100.0)
    script = [True, False, True, False, True, False, True]

    tracker = MultiObjectTracker(track_buffer=30)
    ids = [t[0].track_id if (t := tracker.update([_det(box)] if present else [])) else None for present in script]

    detected_ids = {i for i in ids if i is not None}
    assert len(detected_ids) == 1, f"expected one stable id across alternating misses, got {ids}"


def test_scripted_gap_exceeding_buffer_creates_new_id():
    box = (300.0, 300.0, 360.0, 340.0)
    tracker = MultiObjectTracker(track_buffer=5)

    first = tracker.update([_det(box)])
    original_id = first[0].track_id

    for _ in range(8):  # exceeds track_buffer=5
        assert tracker.update([]) == []

    after_gap = tracker.update([_det(box)])
    assert after_gap[0].track_id != original_id
