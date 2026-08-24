"""ROS 2 adapter around the shared perception.tracking.multi_object_tracker.MultiObjectTracker.

Subscribes to vision_msgs/Detection2DArray, converts to perception.common.types.Detection[],
calls the shared tracker, converts the resulting Track[] to
auv_perception_msgs/TrackedObject2DArray, and publishes. Contains no tracking algorithm of
its own — that lives in perception/tracking/, the same module tests/unit/test_tracking*.py
exercise directly, without ROS.
"""

import rclpy
from auv_perception_msgs.msg import TrackedObject2D, TrackedObject2DArray
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from vision_msgs.msg import Detection2DArray

from perception.common.types import Detection
from perception.tracking.multi_object_tracker import MultiObjectTracker

# Same real-time rationale as DetectorNode's STREAM_QOS (see detector_node.py) — tracks are
# just as much a live stream as detections; a stale track report is not worth queuing for.
STREAM_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


def detections_msg_to_detections(msg: Detection2DArray) -> list[Detection]:
    """vision_msgs/Detection2DArray -> perception.common.types.Detection[].

    vision_msgs' ObjectHypothesis.class_id is a string (DetectorNode populates it from
    YoloDetector's class_name, see detector_node.detections_to_msg) — there is no numeric
    class id recoverable at this ROS boundary. perception.common.types.Detection's
    class_id field is typed `int` for the offline/YOLO path, but MultiObjectTracker only
    ever uses class_id as a hashable per-class grouping key (see
    perception/tracking/multi_object_tracker.py) — it never assumes it's numeric — so using
    the class-name string for both class_id and class_name here is a deliberate, harmless
    reuse of the same field, not a type-safety bug.
    """
    out = []
    for det in msg.detections:
        if not det.results:
            continue
        hyp = det.results[0].hypothesis
        cx, cy = det.bbox.center.position.x, det.bbox.center.position.y
        w, h = det.bbox.size_x, det.bbox.size_y
        xyxy = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        out.append(
            Detection(
                class_id=hyp.class_id,
                class_name=hyp.class_id,
                confidence=hyp.score,
                bbox_xyxy=xyxy,
            )
        )
    return out


def tracks_to_msg(tracks, header) -> TrackedObject2DArray:
    """perception.tracking.types.Track[] -> auv_perception_msgs/TrackedObject2DArray. Pure
    conversion, no ROS node state — unit-testable without spinning a node."""
    out = TrackedObject2DArray()
    out.header = header

    for t in tracks:
        x1, y1, x2, y2 = t.bbox_xyxy

        obj = TrackedObject2D()
        obj.header = header
        obj.track_id = t.track_id
        obj.class_name = t.class_name
        obj.confidence = float(t.confidence)
        obj.center_x = (x1 + x2) / 2.0
        obj.center_y = (y1 + y2) / 2.0
        obj.width = x2 - x1
        obj.height = y2 - y1
        obj.age = t.age
        obj.hits = t.hits
        obj.missed_frames = t.time_since_update

        out.tracks.append(obj)

    return out


class TrackerNode(Node):
    def __init__(self):
        super().__init__("perception_tracker_node")

        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("tracks_topic", "/perception/tracks")
        self.declare_parameter("track_high_thresh", 0.5)
        self.declare_parameter("track_low_thresh", 0.1)
        self.declare_parameter("match_thresh", 0.2)  # min IoU, see perception/tracking/byte_tracker.py docstring
        self.declare_parameter("low_conf_match_thresh", 0.5)
        self.declare_parameter("track_buffer", 30)
        # NOT currently used to rescale the Kalman filter (see
        # perception/tracking/kalman.py — a fixed one-step-per-update() model). Exposed
        # here per Task 2.10 so the fixed-frame-spacing assumption is at least
        # configurable/documented rather than silently hardcoded: track_buffer is a count
        # of *processed update() calls*, not wall-clock seconds, and if the incoming
        # detection rate varies (dropped frames, variable replay rate), the effective time
        # tolerance of track_buffer scales with it, not with real elapsed time. See
        # ../README.md "Timestamp handling" for the measured effect of this on real replay.
        self.declare_parameter("frame_rate", 30)

        detections_topic = self.get_parameter("detections_topic").value
        tracks_topic = self.get_parameter("tracks_topic").value

        self.tracker = MultiObjectTracker(
            track_high_thresh=self.get_parameter("track_high_thresh").value,
            track_low_thresh=self.get_parameter("track_low_thresh").value,
            match_thresh=self.get_parameter("match_thresh").value,
            low_conf_match_thresh=self.get_parameter("low_conf_match_thresh").value,
            track_buffer=self.get_parameter("track_buffer").value,
        )

        self.subscription = self.create_subscription(
            Detection2DArray, detections_topic, self._on_detections, STREAM_QOS
        )
        self.publisher = self.create_publisher(TrackedObject2DArray, tracks_topic, STREAM_QOS)

        self.get_logger().info(
            f"perception_tracker_node up: {detections_topic} -> {tracks_topic} "
            f"(track_high_thresh={self.get_parameter('track_high_thresh').value}, "
            f"track_low_thresh={self.get_parameter('track_low_thresh').value}, "
            f"track_buffer={self.get_parameter('track_buffer').value})"
        )

    def _on_detections(self, msg: Detection2DArray):
        detections = detections_msg_to_detections(msg)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        tracks = self.tracker.update(detections, timestamp=stamp)
        self.publisher.publish(tracks_to_msg(tracks, msg.header))


def main(args=None):
    rclpy.init(args=args)
    node = TrackerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
