"""Task 2.14: Detection2DArray -> TrackerNode -> TrackedObject2DArray integration tests.

Publishes several SEQUENTIAL Detection2DArray messages (tracking cannot be meaningfully
tested with only one message) and verifies message-published, header-preserved,
track-ID-present, bbox-valid, class-preserved.
"""

import time

import pytest
import rclpy
from auv_perception_msgs.msg import TrackedObject2DArray
from rclpy.executors import SingleThreadedExecutor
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
