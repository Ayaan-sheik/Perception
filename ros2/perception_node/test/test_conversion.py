"""Task 1.8/1.9 Test C + D: pure Detection[] -> vision_msgs/Detection2DArray conversion math.
No rclpy node needed — detections_to_msg() takes no ROS node state, only message types, so
this can run as a plain function test.
"""

import pytest
from std_msgs.msg import Header
from vision_msgs.msg import Detection2DArray

from perception.common.types import Detection
from perception_node.detector_node import detections_to_msg


def test_bbox_center_and_size_conversion():
    header = Header()
    header.frame_id = "test_frame"

    det = Detection(
        class_id=0,
        class_name="gate",
        confidence=0.9,
        bbox_xyxy=(100.0, 50.0, 300.0, 150.0),
    )
    msg = detections_to_msg([det], header)

    assert len(msg.detections) == 1
    d = msg.detections[0]
    assert d.bbox.center.position.x == pytest.approx(200.0)
    assert d.bbox.center.position.y == pytest.approx(100.0)
    assert d.bbox.size_x == pytest.approx(200.0)
    assert d.bbox.size_y == pytest.approx(100.0)
    assert len(d.results) == 1
    assert d.results[0].hypothesis.class_id == "gate"
    assert d.results[0].hypothesis.score == pytest.approx(0.9)


def test_header_is_propagated_to_array_and_each_detection():
    header = Header()
    header.frame_id = "front_camera_optical_frame"
    header.stamp.sec = 42
    header.stamp.nanosec = 123

    det = Detection(class_id=1, class_name="buoy", confidence=0.5, bbox_xyxy=(0.0, 0.0, 10.0, 10.0))
    msg = detections_to_msg([det], header)

    assert msg.header.frame_id == "front_camera_optical_frame"
    assert msg.header.stamp.sec == 42
    assert msg.header.stamp.nanosec == 123
    assert msg.detections[0].header.frame_id == "front_camera_optical_frame"
    assert msg.detections[0].header.stamp.sec == 42


def test_empty_detections_produces_valid_empty_array():
    header = Header()
    header.frame_id = "test_frame"
    msg = detections_to_msg([], header)

    assert isinstance(msg, Detection2DArray)
    assert msg.header.frame_id == "test_frame"
    assert len(msg.detections) == 0


def test_multiple_detections_all_converted():
    header = Header()
    dets = [
        Detection(class_id=0, class_name="gate", confidence=0.8, bbox_xyxy=(0.0, 0.0, 10.0, 10.0)),
        Detection(class_id=2, class_name="bins", confidence=0.4, bbox_xyxy=(20.0, 20.0, 40.0, 60.0)),
    ]
    msg = detections_to_msg(dets, header)

    assert len(msg.detections) == 2
    assert msg.detections[1].bbox.size_x == pytest.approx(20.0)
    assert msg.detections[1].bbox.size_y == pytest.approx(40.0)
    assert msg.detections[1].results[0].hypothesis.class_id == "bins"
