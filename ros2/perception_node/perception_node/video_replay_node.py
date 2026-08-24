"""Publishes frames from a recorded video file as sensor_msgs/Image, for exercising the
perception pipeline end-to-end without a physical camera. This is a development/testing
tool, not a camera driver: the whole point is that `video_replay_node` and a future ZED
driver node are interchangeable publishers of the same /camera/front/image_raw topic/type —
detector_node.py does not know or care which one is running. See ../README.md "Camera
abstraction readiness".
"""

from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image

STREAM_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)

# Used only when a video file's own FPS metadata is missing/zero/invalid — see the
# CAP_PROP_FPS check below. Never silently used to misrepresent measured throughput.
FALLBACK_FPS = 30.0


class VideoReplayNode(Node):
    def __init__(self):
        super().__init__("video_replay_node")

        self.declare_parameter("video_path", "")
        self.declare_parameter("image_topic", "/camera/front/image_raw")
        self.declare_parameter("frame_id", "front_camera_optical_frame")
        self.declare_parameter("publish_rate", 0.0)  # 0.0 -> use the video's native FPS
        self.declare_parameter("loop", True)
        self.declare_parameter("start_frame", 0)

        video_path = self.get_parameter("video_path").value
        self.image_topic = self.get_parameter("image_topic").value
        self.frame_id = self.get_parameter("frame_id").value
        requested_rate = self.get_parameter("publish_rate").value
        self.loop = bool(self.get_parameter("loop").value)
        self.start_frame = int(self.get_parameter("start_frame").value)

        if not video_path:
            raise ValueError(
                "video_path parameter is required, e.g. "
                "--ros-args -p video_path:=/workspace/videos/robosub_test_holdout.mp4"
            )
        if not Path(video_path).exists():
            raise FileNotFoundError(f"video not found: {video_path}")

        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            raise RuntimeError(f"OpenCV could not open video (invalid/corrupt file?): {video_path}")

        native_fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not native_fps or native_fps != native_fps or native_fps <= 0:  # 0, NaN, or negative
            self.get_logger().warn(
                f"video reports invalid FPS metadata ({native_fps!r}); falling back to "
                f"{FALLBACK_FPS} FPS. This is a replay-rate fallback, not a measured camera rate."
            )
            native_fps = FALLBACK_FPS
        self.fps = requested_rate if requested_rate and requested_rate > 0 else native_fps

        if self.start_frame > 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

        self.bridge = CvBridge()
        self.publisher = self.create_publisher(Image, self.image_topic, STREAM_QOS)
        self.frames_published = 0
        self.timer = self.create_timer(1.0 / self.fps, self._publish_next_frame)

        self.get_logger().info(
            f"video_replay_node up: video={video_path} fps={self.fps:.2f} loop={self.loop} "
            f"start_frame={self.start_frame} -> {self.image_topic}"
        )

    def _publish_next_frame(self):
        ok, frame = self.capture.read()

        if not ok:
            if not self.loop:
                self.get_logger().info(
                    f"video_replay_node: end of video after {self.frames_published} frames, "
                    "loop=false — stopping (node stays alive, timer stopped)."
                )
                self.timer.cancel()
                return

            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
            ok, frame = self.capture.read()
            if not ok:
                # Re-read after seeking to start_frame still failed — a genuinely broken
                # video, not just a normal EOF. Stop cleanly rather than spin forever
                # publishing nothing or crashing with an unhandled exception.
                self.get_logger().error(
                    "video_replay_node: failed to read a frame even after looping back to "
                    "start_frame — stopping timer. Check the video file."
                )
                self.timer.cancel()
                return

        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.publisher.publish(msg)
        self.frames_published += 1

    def destroy_node(self):
        self.capture.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    try:
        node = VideoReplayNode()
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        # Controlled, logged failure to start (bad/missing video_path) rather than an
        # unhandled traceback mid-spin.
        print(f"video_replay_node failed to start: {exc}")
        rclpy.shutdown()
        raise SystemExit(1)

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
