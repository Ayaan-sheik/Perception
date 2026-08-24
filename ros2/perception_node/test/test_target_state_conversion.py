"""Pure conversion-function tests for target_state_node.py — no rclpy node needed, just
message construction, mirroring test_tracker_conversion.py's style.
"""

import pytest
from auv_perception_msgs.msg import Target2D, TrackedObject2D, TrackedObject2DArray
from std_msgs.msg import Header

from perception.targets.types import Target, TargetState
from perception_node.target_state_node import tracks_msg_to_tracks, targets_to_msg


def _tracked_object(track_id, class_name, cx, cy, w, h, confidence=0.8):
    obj = TrackedObject2D()
    obj.track_id = track_id
    obj.class_name = class_name
    obj.confidence = confidence
    obj.center_x = cx
    obj.center_y = cy
    obj.width = w
    obj.height = h
    obj.age = 3
    obj.hits = 3
    obj.missed_frames = 0
    return obj


def test_tracks_msg_to_tracks_converts_bbox_and_class():
    msg = TrackedObject2DArray()
    msg.tracks.append(_tracked_object(5, "gate", 200.0, 100.0, 200.0, 100.0))

    tracks = tracks_msg_to_tracks(msg)
    assert len(tracks) == 1
    t = tracks[0]
    assert t.track_id == 5
    assert t.class_name == "gate"
    assert t.confidence == pytest.approx(0.8)
    assert t.bbox_xyxy == pytest.approx((100.0, 50.0, 300.0, 150.0))


def test_tracks_msg_to_tracks_empty_array():
    assert tracks_msg_to_tracks(TrackedObject2DArray()) == []


def test_targets_to_msg_fields():
    header = Header()
    header.frame_id = "front_camera_optical_frame"
    header.stamp.sec = 7
    header.stamp.nanosec = 42

    target = Target(
        target_id=1,
        source_track_id=5,
        class_name="gate",
        state=TargetState.CONFIRMED,
        bbox_xyxy=(100.0, 50.0, 300.0, 150.0),
        confidence=0.77,
        smoothed_confidence=0.7,
        first_seen=1.0,
        last_seen=1.3,
        observation_count=3,
        consecutive_hits=3,
        consecutive_misses=0,
    )
    msg = targets_to_msg([target], header)

    assert msg.header.frame_id == "front_camera_optical_frame"
    assert len(msg.targets) == 1
    obj = msg.targets[0]
    assert obj.target_id == 1
    assert obj.source_track_id == 5
    assert obj.class_name == "gate"
    assert obj.state == Target2D.CONFIRMED
    assert obj.confidence == pytest.approx(0.77)
    assert obj.smoothed_confidence == pytest.approx(0.7)
    assert (obj.center_x, obj.center_y) == pytest.approx((200.0, 100.0))
    assert (obj.width, obj.height) == pytest.approx((200.0, 100.0))
    assert obj.first_seen.sec == 1
    assert obj.last_seen.sec == 1
    assert obj.last_seen.nanosec == pytest.approx(300000000, abs=1000)
    assert obj.observation_count == 3


def test_targets_to_msg_empty_list():
    msg = targets_to_msg([], Header())
    assert msg.targets == []


def test_targets_to_msg_state_mapping():
    header = Header()
    for state, expected in (
        (TargetState.CANDIDATE, Target2D.CANDIDATE),
        (TargetState.CONFIRMED, Target2D.CONFIRMED),
        (TargetState.LOST, Target2D.LOST),
    ):
        target = Target(
            target_id=1,
            source_track_id=1,
            class_name="buoy",
            state=state,
            bbox_xyxy=(0.0, 0.0, 10.0, 10.0),
            confidence=0.5,
            smoothed_confidence=0.5,
            first_seen=0.0,
            last_seen=0.0,
            observation_count=1,
            consecutive_hits=1,
            consecutive_misses=0,
        )
        msg = targets_to_msg([target], header)
        assert msg.targets[0].state == expected
