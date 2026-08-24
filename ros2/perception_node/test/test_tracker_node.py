"""Task 2.14: Detection2DArray -> TrackerNode -> TrackedObject2DArray integration tests.

Publishes several SEQUENTIAL Detection2DArray messages (tracking cannot be meaningfully
tested with only one message) and verifies message-published, header-preserved,
track-ID-present, bbox-valid, class-preserved.
"""

import time

import numpy as np
import pytest
import rclpy
from auv_perception_msgs.msg import TrackedObject2DArray
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from perception_node.tracker_node import STREAM_QOS, TrackerNode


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


def _detections_msg(frame_id, stamp_sec, cx, class_id="gate", score=0.8, w=60.0, h=40.0):
    msg = Detection2DArray()
    msg.header = Header()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = stamp_sec

    d = Detection2D()
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = class_id
    hyp.hypothesis.score = score
    d.results.append(hyp)
    d.bbox.center.position.x = cx
    d.bbox.center.position.y = 100.0
    d.bbox.size_x = w
    d.bbox.size_y = h
    msg.detections.append(d)
    return msg


def test_sequential_messages_produce_stable_track_id_and_preserve_header():
    node = TrackerNode()
    harness = rclpy.create_node("test_tracker_harness")
    received = []
    harness.create_subscription(TrackedObject2DArray, "/perception/tracks", received.append, STREAM_QOS)
    pub = harness.create_publisher(Detection2DArray, "/perception/detections", STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: pub.get_subscription_count() > 0, timeout_s=5.0)

    x = 100.0
    for i in range(5):
        msg = _detections_msg("front_camera_optical_frame", stamp_sec=i, cx=x)
        pub.publish(msg)
        assert _spin_until(executor, lambda: len(received) == i + 1, timeout_s=5.0), (
            f"no TrackedObject2DArray received for message {i}"
        )
        x += 5.0

    node.destroy_node()
    harness.destroy_node()

    assert len(received) == 5
    track_ids = set()
    for i, msg in enumerate(received):
        assert len(msg.tracks) == 1, f"expected 1 track at frame {i}, got {len(msg.tracks)}"
        obj = msg.tracks[0]
        assert msg.header.frame_id == "front_camera_optical_frame"
        assert msg.header.stamp.sec == i
        assert obj.class_name == "gate"
        assert obj.width > 0 and obj.height > 0
        track_ids.add(obj.track_id)

    assert len(track_ids) == 1, f"expected one stable track_id across 5 sequential frames, got {track_ids}"


def test_empty_detections_publishes_valid_empty_tracks_array():
    node = TrackerNode()
    harness = rclpy.create_node("test_tracker_harness_empty")
    received = []
    harness.create_subscription(TrackedObject2DArray, "/perception/tracks", received.append, STREAM_QOS)
    pub = harness.create_publisher(Detection2DArray, "/perception/detections", STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: pub.get_subscription_count() > 0, timeout_s=5.0)

    empty = Detection2DArray()
    empty.header.frame_id = "front_camera_optical_frame"
    pub.publish(empty)

    assert _spin_until(executor, lambda: len(received) == 1, timeout_s=5.0)

    node.destroy_node()
    harness.destroy_node()

    assert received[0].tracks == []
    assert received[0].header.frame_id == "front_camera_optical_frame"


def _textured_image_msg(frame_id, stamp_sec, seed=0, shift=0):
    """Synthetic textured grayscale-as-bgr8 image for GMC exercise — same construction as
    tests/unit/test_motion.py, just wrapped as a sensor_msgs/Image via cv_bridge."""
    import cv2

    rng = np.random.RandomState(seed)
    gray = (rng.rand(120, 160) * 255).astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (7, 7), 2.0)
    for _ in range(20):
        cx, cy = rng.randint(15, 145), rng.randint(15, 105)
        cv2.circle(gray, (cx, cy), rng.randint(6, 12), int(rng.randint(0, 255)), -1)
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    gray = cv2.warpAffine(gray, M, (160, 120), borderMode=cv2.BORDER_REPLICATE)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    msg = CvBridge().cv2_to_imgmsg(bgr, encoding="bgr8")
    msg.header = Header()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = stamp_sec
    return msg


def test_gmc_enabled_publishes_tracks_and_does_not_crash():
    """Task 3.5.21/3.5.22: with gmc='ecc' and image/detection stamps matched, the node
    should exercise the motion-compensation path without crashing and still publish a
    TrackedObject2DArray each frame — exact track-ID behavior on 2 synthetic frames isn't
    asserted here (that's covered by the deterministic core tests in
    tests/unit/test_tracking_gmc.py); this is an integration smoke test for the ROS wiring
    (image subscription, exact-stamp matching, fallback) itself."""
    node = TrackerNode(parameter_overrides=[Parameter("gmc", value="ecc")])
    harness = rclpy.create_node("test_tracker_harness_gmc")
    received = []
    harness.create_subscription(TrackedObject2DArray, "/perception/tracks", received.append, STREAM_QOS)
    det_pub = harness.create_publisher(Detection2DArray, "/perception/detections", STREAM_QOS)
    img_pub = harness.create_publisher(Image, "/camera/front/image_raw", STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: det_pub.get_subscription_count() > 0, timeout_s=5.0)
    assert _spin_until(executor, lambda: img_pub.get_subscription_count() > 0, timeout_s=5.0)

    for i in range(3):
        img_pub.publish(_textured_image_msg("front_camera_optical_frame", stamp_sec=i, shift=i * 10))
        executor.spin_once(timeout_sec=0.2)  # let the image callback land before the matching detections
        msg = _detections_msg("front_camera_optical_frame", stamp_sec=i, cx=100.0 + i * 10)
        det_pub.publish(msg)
        assert _spin_until(executor, lambda: len(received) == i + 1, timeout_s=5.0), (
            f"no TrackedObject2DArray received for message {i} with gmc enabled"
        )

    node.destroy_node()
    harness.destroy_node()

    assert len(received) == 3
    for msg in received:
        assert len(msg.tracks) <= 1


def test_gmc_missing_image_falls_back_without_blocking():
    """No image ever published (or stamp never matches) — GMC must fall back to plain
    ByteTrack, not block waiting for a frame that will never arrive (Task 3.5.22)."""
    node = TrackerNode(parameter_overrides=[Parameter("gmc", value="ecc")])
    harness = rclpy.create_node("test_tracker_harness_gmc_noimg")
    received = []
    harness.create_subscription(TrackedObject2DArray, "/perception/tracks", received.append, STREAM_QOS)
    pub = harness.create_publisher(Detection2DArray, "/perception/detections", STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: pub.get_subscription_count() > 0, timeout_s=5.0)

    pub.publish(_detections_msg("front_camera_optical_frame", stamp_sec=0, cx=100.0))
    assert _spin_until(executor, lambda: len(received) == 1, timeout_s=5.0)

    node.destroy_node()
    harness.destroy_node()

    assert len(received[0].tracks) == 1
