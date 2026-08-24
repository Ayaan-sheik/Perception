"""Pure conversion-function tests for tracker_node.py — no rclpy node needed, just message
construction, mirroring test_conversion.py's style for detector_node.
"""

import pytest
from std_msgs.msg import Header
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from perception.tracking.types import Track
from perception_node.tracker_node import detections_msg_to_detections, tracks_to_msg


def _detection2d(class_id, score, cx, cy, w, h):
    d = Detection2D()
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = class_id
    hyp.hypothesis.score = score
    d.results.append(hyp)
    d.bbox.center.position.x = cx
    d.bbox.center.position.y = cy
    d.bbox.size_x = w
    d.bbox.size_y = h
    return d


def test_detections_msg_to_detections_converts_bbox_and_class():
    msg = Detection2DArray()
    msg.detections.append(_detection2d("gate", 0.8, 200.0, 100.0, 200.0, 100.0))

    detections = detections_msg_to_detections(msg)
    assert len(detections) == 1
    det = detections[0]
    assert det.class_name == "gate"
    assert det.confidence == pytest.approx(0.8)
    x1, y1, x2, y2 = det.bbox_xyxy
    assert (x1, y1, x2, y2) == pytest.approx((100.0, 50.0, 300.0, 150.0))


def test_detections_msg_to_detections_skips_results_free_entries():
    msg = Detection2DArray()
    msg.detections.append(Detection2D())  # no .results appended
    assert detections_msg_to_detections(msg) == []


def test_detections_msg_to_detections_empty_array():
    assert detections_msg_to_detections(Detection2DArray()) == []


def test_tracks_to_msg_fields():
    header = Header()
    header.frame_id = "front_camera_optical_frame"
    header.stamp.sec = 7
    header.stamp.nanosec = 42

    track = Track(
        track_id=3,
        class_id=0,
        class_name="gate",
        confidence=0.77,
        bbox_xyxy=(100.0, 50.0, 300.0, 150.0),
        state="ACTIVE",
        age=12,
        hits=10,
        time_since_update=0,
    )
    msg = tracks_to_msg([track], header)

    assert msg.header.frame_id == "front_camera_optical_frame"
    assert msg.header.stamp.sec == 7
    assert len(msg.tracks) == 1
    obj = msg.tracks[0]
    assert obj.track_id == 3
    assert obj.class_name == "gate"
    assert obj.confidence == pytest.approx(0.77)
    assert (obj.center_x, obj.center_y) == pytest.approx((200.0, 100.0))
    assert (obj.width, obj.height) == pytest.approx((200.0, 100.0))
    assert obj.age == 12
    assert obj.hits == 10
    assert obj.missed_frames == 0
    assert obj.header.frame_id == "front_camera_optical_frame"


def test_tracks_to_msg_empty_list():
    msg = tracks_to_msg([], Header())
    assert msg.tracks == []
