"""Phase 3.5 Task 3.5.14 — synthetic detection-stream tests proving GMC actually rescues
track identity across a camera pan that would otherwise collapse IoU to ~0, without it
merging genuinely distinct objects. All synthetic, deterministic; no real video/model.
"""

from perception.common.types import Detection
from perception.tracking.motion.base import MotionEstimate
from perception.tracking.multi_object_tracker import MultiObjectTracker


def _det(class_id, class_name, xyxy, conf=0.9):
    return Detection(class_id=class_id, class_name=class_name, confidence=conf, bbox_xyxy=xyxy)


def _pan_estimate(dx, dy=0.0, valid=True):
    return MotionEstimate(
        matrix=((1.0, 0.0, dx), (0.0, 1.0, dy)),
        valid=valid,
        quality=0.9,
        translation_px=(dx**2 + dy**2) ** 0.5,
        rotation_deg=0.0,
        scale=1.0,
        num_features=50,
        num_inliers=45,
        runtime_ms=1.0,
    )


# --- Test: without GMC, a hard camera pan spawns a new track ID --------------------------

def test_hard_pan_without_gmc_breaks_id():
    tracker = MultiObjectTracker()
    t1 = tracker.update([_det(0, "gate", (100.0, 100.0, 140.0, 140.0))])
    assert len(t1) == 1
    id1 = t1[0].track_id

    # Same physical object, but the camera panned 60px right between frames — IoU(prev
    # predicted box, new box) = 0.
    t2 = tracker.update([_det(0, "gate", (160.0, 100.0, 200.0, 140.0))])
    assert len(t2) == 1
    id2 = t2[0].track_id

    assert id2 != id1, "sanity check: plain ByteTrack really does lose identity on this pan"


# --- Test: with valid GMC, the same pan preserves the track ID ---------------------------

def test_hard_pan_with_gmc_preserves_id():
    tracker = MultiObjectTracker()
    t1 = tracker.update([_det(0, "gate", (100.0, 100.0, 140.0, 140.0))], global_motion=_pan_estimate(0))
    id1 = t1[0].track_id

    pan = _pan_estimate(dx=60.0)
    t2 = tracker.update([_det(0, "gate", (160.0, 100.0, 200.0, 140.0))], global_motion=pan)

    assert len(t2) == 1
    assert t2[0].track_id == id1, "GMC should have compensated the prediction and kept the same ID"


# --- Test: two objects panning together keep distinct, stable IDs ------------------------

def test_two_objects_pan_together_keep_distinct_ids():
    tracker = MultiObjectTracker()
    t1 = tracker.update(
        [
            _det(0, "gate", (100.0, 100.0, 140.0, 140.0)),
            _det(0, "gate", (300.0, 100.0, 340.0, 140.0)),
        ],
        global_motion=_pan_estimate(0),
    )
    ids1 = {t.track_id for t in t1}
    assert len(ids1) == 2

    pan = _pan_estimate(dx=50.0)
    t2 = tracker.update(
        [
            _det(0, "gate", (150.0, 100.0, 190.0, 140.0)),
            _det(0, "gate", (350.0, 100.0, 390.0, 140.0)),
        ],
        global_motion=pan,
    )
    ids2 = {t.track_id for t in t2}

    assert ids2 == ids1, "both objects should keep their own IDs, not merge into one"


# --- Test: different classes don't interfere under GMC -----------------------------------

def test_different_classes_unaffected_by_each_other_under_gmc():
    tracker = MultiObjectTracker()
    t1 = tracker.update(
        [
            _det(0, "gate", (100.0, 100.0, 140.0, 140.0)),
            _det(1, "buoy", (100.0, 200.0, 130.0, 230.0)),
        ],
        global_motion=_pan_estimate(0),
    )
    gate_id, buoy_id = None, None
    for t in t1:
        if t.class_name == "gate":
            gate_id = t.track_id
        else:
            buoy_id = t.track_id

    pan = _pan_estimate(dx=45.0)
    t2 = tracker.update(
        [
            _det(0, "gate", (145.0, 100.0, 185.0, 140.0)),
            _det(1, "buoy", (145.0, 200.0, 175.0, 230.0)),
        ],
        global_motion=pan,
    )
    for t in t2:
        if t.class_name == "gate":
            assert t.track_id == gate_id
        else:
            assert t.track_id == buoy_id


# --- Test: temporary miss survives a pan, then recovers with the same ID -----------------

def test_temporary_miss_survives_pan_with_gmc():
    tracker = MultiObjectTracker()
    t1 = tracker.update([_det(0, "gate", (100.0, 100.0, 140.0, 140.0))], global_motion=_pan_estimate(0))
    id1 = t1[0].track_id

    # Missed entirely for one frame, camera keeps panning.
    tracker.update([], global_motion=_pan_estimate(dx=30.0))

    # Reappears further along the pan — total accumulated shift ~60px from the first frame.
    t3 = tracker.update([_det(0, "gate", (160.0, 100.0, 200.0, 140.0))], global_motion=_pan_estimate(dx=30.0))
    assert len(t3) == 1
    assert t3[0].track_id == id1


# --- Test: invalid GMC estimate falls back safely (no crash, no bogus compensation) ------

def test_invalid_gmc_falls_back_to_plain_bytetrack():
    tracker = MultiObjectTracker()
    t1 = tracker.update([_det(0, "gate", (100.0, 100.0, 140.0, 140.0))], global_motion=_pan_estimate(0, valid=False))
    id1 = t1[0].track_id

    # Object itself moves a small, IoU-recoverable amount; motion estimate is marked
    # invalid (as if the estimator failed this frame) and must be ignored, not applied.
    small_move = _pan_estimate(dx=5.0, valid=False)
    t2 = tracker.update([_det(0, "gate", (105.0, 100.0, 145.0, 140.0))], global_motion=small_move)

    assert len(t2) == 1
    assert t2[0].track_id == id1  # still recoverable by plain IoU at this small a shift


def test_none_global_motion_behaves_like_phase2():
    tracker = MultiObjectTracker()
    t1 = tracker.update([_det(0, "gate", (100.0, 100.0, 140.0, 140.0))])
    id1 = t1[0].track_id
    t2 = tracker.update([_det(0, "gate", (102.0, 100.0, 142.0, 140.0))])
    assert t2[0].track_id == id1
