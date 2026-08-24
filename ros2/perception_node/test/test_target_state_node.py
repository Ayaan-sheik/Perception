"""Task 3.20: TrackedObject2DArray -> TargetStateNode -> Target2DArray integration tests.

Publishes several SEQUENTIAL TrackedObject2DArray messages with explicit timestamps
(temporal logic cannot be meaningfully tested with only one message) and verifies
CANDIDATE publication, CONFIRMED transition, LOST transition, header behavior, class
preservation, target ID stability, and empty-input handling.
"""

import time

import pytest
import rclpy
from auv_perception_msgs.msg import Target2D, Target2DArray, TrackedObject2D, TrackedObject2DArray
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import Header

from perception_node.target_state_node import STREAM_QOS, TargetStateNode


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


def _tracks_msg(frame_id, stamp_sec, track_id=1, class_name="gate", cx=100.0, score=0.8):
    msg = TrackedObject2DArray()
    msg.header = Header()
    msg.header.frame_id = frame_id
    msg.header.stamp.sec = int(stamp_sec)
    msg.header.stamp.nanosec = int(round((stamp_sec - int(stamp_sec)) * 1e9))

    obj = TrackedObject2D()
    obj.track_id = track_id
    obj.class_name = class_name
    obj.confidence = score
    obj.center_x = cx
    obj.center_y = 100.0
    obj.width = 60.0
    obj.height = 40.0
    obj.age = 1
    obj.hits = 1
    obj.missed_frames = 0
    msg.tracks.append(obj)
    return msg


def _make_harness():
    node = TargetStateNode()
    # disable the wall-clock stale timer for these tests — we drive all timing explicitly
    # via message timestamps to keep the test deterministic and fast.
    if node._stale_timer is not None:
        node._stale_timer.cancel()

    harness = rclpy.create_node("test_target_state_harness")
    received = []
    harness.create_subscription(Target2DArray, "/perception/targets", received.append, STREAM_QOS)
    pub = harness.create_publisher(TrackedObject2DArray, "/perception/tracks", STREAM_QOS)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(harness)

    assert _spin_until(executor, lambda: pub.get_subscription_count() > 0, timeout_s=5.0)
    return node, harness, executor, received, pub


def test_candidate_then_confirmed_transition_and_header_preserved():
    node, harness, executor, received, pub = _make_harness()

    stamps = [0.0, 0.1, 0.2]
    for i, ts in enumerate(stamps):
        pub.publish(_tracks_msg("front_camera_optical_frame", ts))
        assert _spin_until(executor, lambda: len(received) == i + 1, timeout_s=5.0), (
            f"no Target2DArray received for message {i}"
        )

    node.destroy_node()
    harness.destroy_node()

    assert len(received) == 3
    for msg in received:
        assert msg.header.frame_id == "front_camera_optical_frame"
        assert len(msg.targets) == 1
        assert msg.targets[0].class_name == "gate"

    assert received[0].targets[0].state == Target2D.CANDIDATE
    assert received[1].targets[0].state == Target2D.CANDIDATE
    assert received[2].targets[0].state == Target2D.CONFIRMED

    target_ids = {msg.targets[0].target_id for msg in received}
    assert len(target_ids) == 1, f"expected a stable target_id, got {target_ids}"

    source_track_ids = {msg.targets[0].source_track_id for msg in received}
    assert source_track_ids == {1}


def test_confirmed_target_transitions_to_lost_after_timeout():
    node, harness, executor, received, pub = _make_harness()

    for i, ts in enumerate((0.0, 0.1, 0.2)):
        pub.publish(_tracks_msg("front_camera_optical_frame", ts))
        assert _spin_until(executor, lambda: len(received) == i + 1, timeout_s=5.0)
    assert received[-1].targets[0].state == Target2D.CONFIRMED

    # publish an empty tracks message far enough past lost_timeout_sec (default 1.0s)
    empty = TrackedObject2DArray()
    empty.header.frame_id = "front_camera_optical_frame"
    empty.header.stamp.sec = 2
    before = len(received)
    pub.publish(empty)
    assert _spin_until(executor, lambda: len(received) == before + 1, timeout_s=5.0)

    node.destroy_node()
    harness.destroy_node()

    last = received[-1]
    # LOST targets are still retained/published (Task 3.8) — the target is not gone, just
    # no longer currently observed.
    assert len(last.targets) == 1
    assert last.targets[0].state == Target2D.LOST
    assert last.targets[0].source_track_id == 1


def test_empty_tracks_message_does_not_crash_and_publishes_empty_array():
    node, harness, executor, received, pub = _make_harness()

    empty = TrackedObject2DArray()
    empty.header.frame_id = "front_camera_optical_frame"
    pub.publish(empty)

    assert _spin_until(executor, lambda: len(received) == 1, timeout_s=5.0)

    node.destroy_node()
    harness.destroy_node()

    assert received[0].targets == []
    assert received[0].header.frame_id == "front_camera_optical_frame"
