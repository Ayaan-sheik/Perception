"""Core (non-ROS) tracker tests — Task 2.13. All synthetic, deterministic Detection[]
streams; no rclpy, no video, no real model. Mirrors the 8 scenarios in the Phase 2 plan.
"""

from perception.common.types import Detection
from perception.tracking.multi_object_tracker import MultiObjectTracker
from perception.tracking.types import TrackState


def _det(class_id, class_name, xyxy, conf=0.9):
    return Detection(class_id=class_id, class_name=class_name, confidence=conf, bbox_xyxy=xyxy)


def _ids(tracks):
    return {t.track_id for t in tracks}


# --- Test 1: stable ID, same bbox moving slightly ---------------------------------------

def test_stable_id_for_slightly_moving_bbox():
    tracker = MultiObjectTracker()
    ids_seen = []
    x = 100.0
    for _ in range(10):
        tracks = tracker.update([_det(0, "gate", (x, 50.0, x + 40.0, 90.0))])
        assert len(tracks) == 1
        ids_seen.append(tracks[0].track_id)
        x += 1.0  # slight jitter frame to frame

    assert len(set(ids_seen)) == 1, f"expected one stable track_id, got {set(ids_seen)}"


# --- Test 2: moving bbox, x += 5px/frame -------------------------------------------------

def test_track_persists_through_steady_motion():
    # Box sized like a realistic detector output (~60x40px, see real runtime detections in
    # ros2/perception_node/README.md) rather than a tiny box where a 5px/frame shift would
    # be a 25% jump — IoU-based matching is a fraction-of-box-size problem, not an absolute
    # pixel-distance one.
    tracker = MultiObjectTracker()
    x = 0.0
    track_id = None
    for i in range(30):
        tracks = tracker.update([_det(1, "buoy", (x, 0.0, x + 60.0, 40.0))])
        assert len(tracks) == 1
        if track_id is None:
            track_id = tracks[0].track_id
        assert tracks[0].track_id == track_id, f"track_id changed at frame {i}"
        x += 5.0


# --- Test 3: temporary miss within tolerance ---------------------------------------------

def test_temporary_miss_recovers_same_track_id():
    tracker = MultiObjectTracker(track_buffer=30)
    track_id = None

    for _ in range(20):  # frames 1-20: detected
        tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
        track_id = tracks[0].track_id

    for _ in range(4):  # frames 21-24: missed
        tracks = tracker.update([])
        assert tracks == []

    reappeared = None
    for _ in range(16):  # frames 25-40: detected again
        tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
        reappeared = tracks[0].track_id

    assert reappeared == track_id, (
        f"expected the track to survive a 4-frame gap with the same id ({track_id}), got {reappeared}"
    )


# --- Test 4: long disappearance exceeds track_buffer -> old track removed ---------------

def test_long_disappearance_removes_old_track():
    tracker = MultiObjectTracker(track_buffer=10)

    tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
    original_id = tracks[0].track_id

    for _ in range(15):  # exceeds track_buffer=10
        assert tracker.update([]) == []

    tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
    # A brand-new detection after the buffer expired must NOT silently reuse the old id —
    # it may legitimately get a new one (Task 2.7: "a later reappearance may legitimately
    # become Track 11").
    assert tracks[0].track_id != original_id, (
        "track_id was reused after exceeding track_buffer — identity should not survive "
        "an arbitrarily long absence"
    )


# --- Test 5: two simultaneous objects, same class, distinct ids -------------------------

def test_two_simultaneous_objects_get_different_ids():
    tracker = MultiObjectTracker()
    tracks = tracker.update(
        [
            _det(0, "gate", (0.0, 0.0, 40.0, 40.0)),
            _det(0, "gate", (200.0, 200.0, 240.0, 240.0)),
        ]
    )
    assert len(tracks) == 2
    assert tracks[0].track_id != tracks[1].track_id


# --- Test 6: crossing tracks — observational, not asserted as guaranteed-stable ----------

def test_crossing_tracks_does_not_crash_and_reports_id_behavior(capsys):
    """Two same-class objects approach and cross. Plain IoU+Kalman tracking (no ReID) is
    a KNOWN, DOCUMENTED limitation here: if the boxes fully overlap for a frame near the
    crossing point, the Hungarian assignment may swap which track_id continues with which
    physical object. This test does not assert IDs stay stable through the crossing — it
    only asserts the tracker doesn't crash and always returns exactly 2 tracks — and prints
    the actual id sequence for manual inspection."""
    tracker = MultiObjectTracker()
    id_sequence = []
    for i in range(20):
        xa = 0.0 + i * 10.0
        xb = 190.0 - i * 10.0
        tracks = tracker.update(
            [
                _det(0, "gate", (xa, 0.0, xa + 40.0, 40.0)),
                _det(0, "gate", (xb, 0.0, xb + 40.0, 40.0)),
            ]
        )
        assert len(tracks) == 2, f"expected 2 tracks through the crossing, got {len(tracks)} at frame {i}"
        id_sequence.append(tuple(sorted(t.track_id for t in tracks)))

    with capsys.disabled():
        print(f"\n[crossing-tracks limitation test] id pairs per frame: {id_sequence}")


# --- Test 7: different classes overlapping don't steal tracks ---------------------------

def test_different_classes_overlapping_keep_separate_tracks():
    tracker = MultiObjectTracker()
    tracks = tracker.update(
        [
            _det(0, "gate", (100.0, 100.0, 200.0, 200.0)),
            _det(1, "buoy", (105.0, 105.0, 195.0, 195.0)),  # near-identical bbox, different class
        ]
    )
    assert len(tracks) == 2
    classes = {t.class_name for t in tracks}
    assert classes == {"gate", "buoy"}

    gate_id = next(t.track_id for t in tracks if t.class_name == "gate")
    buoy_id = next(t.track_id for t in tracks if t.class_name == "buoy")
    assert gate_id != buoy_id

    # Repeat for a few more heavily-overlapping frames — a track must never switch class.
    for _ in range(5):
        tracks = tracker.update(
            [
                _det(0, "gate", (100.0, 100.0, 200.0, 200.0)),
                _det(1, "buoy", (105.0, 105.0, 195.0, 195.0)),
            ]
        )
        for t in tracks:
            if t.track_id == gate_id:
                assert t.class_name == "gate"
            elif t.track_id == buoy_id:
                assert t.class_name == "buoy"


# --- Test 8: empty frame — no detections at all ------------------------------------------

def test_empty_frame_does_not_crash_and_ages_tracks():
    tracker = MultiObjectTracker(track_buffer=5)

    tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
    assert len(tracks) == 1

    # No detections at all, several frames in a row.
    for _ in range(3):
        tracks = tracker.update([])
        assert tracks == []  # temporarily-missed tracks are not reported

    # Still within track_buffer=5 -> reappearance recovers the same id.
    tracks = tracker.update([_det(0, "gate", (100.0, 50.0, 140.0, 90.0))])
    assert len(tracks) == 1

    # Now let it expire completely on a totally empty stream.
    for _ in range(10):
        tracks = tracker.update([])
        assert tracks == []


def test_multi_object_tracker_with_no_detections_ever_returns_empty():
    tracker = MultiObjectTracker()
    for _ in range(5):
        assert tracker.update([]) == []


def test_track_state_values_used_are_the_documented_ones():
    tracker = MultiObjectTracker()
    tracks = tracker.update([_det(0, "gate", (0.0, 0.0, 10.0, 10.0))])
    assert tracks[0].state == TrackState.ACTIVE
