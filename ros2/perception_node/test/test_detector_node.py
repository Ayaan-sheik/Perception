"""Task 1.9 Test A + B + D: DetectorNode construction and image -> detections integration,
run against the actual active model (models/best.pt, promoted in Phase 0). Requires rclpy,
cv_bridge, vision_msgs, and the ML deps (torch/ultralytics) all importable — i.e. must run
inside ros2/docker/ (see ../../README.md), not the bare host Python.
"""

import time

import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

from perception_node.detector_node import STREAM_QOS, DetectorNode


@pytest.fixture(autouse=True)
def ros_context():
    rclpy.init()
    yield
    rclpy.shutdown()


def _spin_until(executor, condition, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.1)
        if condition():
            return True
    return False


def test_detector_node_constructs_with_active_model():
    node = DetectorNode()
    try:
        assert node.get_name() == "perception_detector_node"
        assert set(node.detector.class_names.values()) == {"gate", "buoy", "bins", "torpedo_board"}
    finally:
        node.destroy_node()


def _run_roundtrip(conf_threshold_override=None):
    """Publishes one synthetic image, spins both nodes, returns the received Detection2DArray."""
    node = DetectorNode()
    if conf_threshold_override is not None:
        node.conf_threshold = conf_threshold_override

    image_topic = node.get_parameter("image_topic").value
    detections_topic = node.get_parameter("detections_topic").value

    harness = rclpy.create_node("test_harness")
    bridge = CvBridge()
    received = []

    harness.create_subscription(Detection2DArray, detections_topic, received.append, STREAM_QOS)
    pub = harness.create_publisher(Image, image_topic, STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: pub.get_subscription_count() > 0, timeout_s=5.0), (
        "detector node never subscribed to the image topic"
    )

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    img_msg = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
    img_msg.header.frame_id = "test_frame"
    img_msg.header.stamp.sec = 42
    img_msg.header.stamp.nanosec = 123
    pub.publish(img_msg)

    ok = _spin_until(executor, lambda: len(received) > 0, timeout_s=20.0)

    node.destroy_node()
    harness.destroy_node()

    assert ok, "no Detection2DArray received within timeout"
    return received[0]


def test_image_to_detection_topic_preserves_header():
    msg = _run_roundtrip()
    assert isinstance(msg, Detection2DArray)
    assert msg.header.frame_id == "test_frame"
    assert msg.header.stamp.sec == 42
    assert msg.header.stamp.nanosec == 123


def test_zero_detections_still_publishes_valid_empty_array():
    # conf=0.999 filters out every possible detection on a blank black frame — verifies
    # the node publishes a valid (empty) Detection2DArray rather than skipping/crashing.
    msg = _run_roundtrip(conf_threshold_override=0.999)
    assert isinstance(msg, Detection2DArray)
    assert msg.detections == []
