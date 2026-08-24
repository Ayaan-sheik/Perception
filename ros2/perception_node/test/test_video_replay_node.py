"""Task 1.9 Test E + Task 1.10: VideoReplayNode publishes frames from a video file.

The fixture video is generated programmatically at test time (a handful of tiny solid-color
frames) rather than committed to the repo — it exists only to exercise ROS transport
(publisher exists, frames arrive, header fields are set), and is NOT evidence of detector
accuracy. Do not confuse it with real perception validation data.
"""

import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import Image

from perception_node.video_replay_node import STREAM_QOS, VideoReplayNode


def _make_tiny_video(path, n_frames=10, fps=20, size=(64, 48)):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    assert writer.isOpened(), "test fixture video failed to open for writing (missing codec?)"
    for i in range(n_frames):
        frame = np.full((size[1], size[0], 3), (i * 40) % 256, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _spin_until(executor, condition, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.1)
        if condition():
            return True
    return False


def _run_replay(video_path, extra_args=(), min_frames=3, timeout_s=8.0):
    """Starts a fresh rclpy context with parameter overrides passed as ROS CLI args (the
    standard rclpy mechanism — matches how `ros2 run ... --ros-args -p k:=v` works), so
    VideoReplayNode's own declare_parameter() calls pick them up with no test-only code
    path in the node itself."""
    args = [
        "--ros-args",
        "-p",
        f"video_path:={video_path}",
        *extra_args,
    ]
    rclpy.init(args=args)
    try:
        node = VideoReplayNode()
        image_topic = node.get_parameter("image_topic").value

        harness = rclpy.create_node("test_replay_harness")
        received = []
        harness.create_subscription(Image, image_topic, received.append, STREAM_QOS)

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(harness)

        ok = _spin_until(executor, lambda: len(received) >= min_frames, timeout_s=timeout_s)

        node.destroy_node()
        harness.destroy_node()
        return ok, received
    finally:
        rclpy.shutdown()


def test_replay_node_publishes_frames_with_correct_header(tmp_path):
    video_path = tmp_path / "tiny_test_fixture.mp4"
    _make_tiny_video(video_path, n_frames=10, fps=20)

    ok, received = _run_replay(
        video_path,
        extra_args=["-p", "publish_rate:=30.0", "-p", "loop:=false"],
        min_frames=3,
    )

    assert ok, "video_replay_node never published enough frames within timeout"
    assert len(received) >= 3
    for msg in received:
        assert msg.header.frame_id == "front_camera_optical_frame"
        assert msg.encoding == "bgr8"


def test_replay_node_missing_video_raises():
    rclpy.init(args=["--ros-args", "-p", "video_path:=/nonexistent/path/video.mp4"])
    try:
        try:
            VideoReplayNode()
            assert False, "expected FileNotFoundError for a missing video_path"
        except FileNotFoundError:
            pass
    finally:
        rclpy.shutdown()


def test_replay_node_requires_video_path():
    rclpy.init(args=[])
    try:
        try:
            VideoReplayNode()
            assert False, "expected ValueError when video_path is not provided"
        except ValueError:
            pass
    finally:
        rclpy.shutdown()
