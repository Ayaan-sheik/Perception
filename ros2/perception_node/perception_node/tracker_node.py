"""ROS 2 adapter around the shared perception.tracking.multi_object_tracker.MultiObjectTracker.

Subscribes to vision_msgs/Detection2DArray, converts to perception.common.types.Detection[],
calls the shared tracker, converts the resulting Track[] to
auv_perception_msgs/TrackedObject2DArray, and publishes. Contains no tracking algorithm of
its own — that lives in perception/tracking/, the same module tests/unit/test_tracking*.py
exercise directly, without ROS.

Phase 3.5 (Task 3.5.6/3.5.21/3.5.22): optionally also subscribes to the source image topic
to feed perception/tracking/motion/ global motion compensation. Image/detections pairing
uses exact header.stamp matching (DetectorNode copies the source image's header onto its
Detection2DArray unchanged, so an exact match is always possible when both messages have
actually arrived) rather than message_filters' ApproximateTimeSynchronizer — deterministic,
no slop-tolerance tuning needed, and a single-slot "latest image" cache (never unbounded)
means a missing/mismatched image is just a fallback to no GMC this frame, never a block.
"""

import cv2
import rclpy
from auv_perception_msgs.msg import TrackedObject2D, TrackedObject2DArray
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image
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
    def __init__(self, **kwargs):
        """**kwargs forwarded to rclpy.node.Node (e.g. `parameter_overrides=[...]`) so
        tests can enable GMC without a launch file — see test_tracker_node.py."""
        super().__init__("perception_tracker_node", **kwargs)

        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("tracks_topic", "/perception/tracks")
        self.declare_parameter("track_high_thresh", 0.5)
        self.declare_parameter("track_low_thresh", 0.1)
        self.declare_parameter("match_thresh", 0.2)  # min IoU, see perception/tracking/byte_tracker.py docstring
        self.declare_parameter("low_conf_match_thresh", 0.5)
        self.declare_parameter("track_buffer", 30)
        # track_buffer is a count of *processed update() calls* a lost track survives, not
        # wall-clock seconds (Task 3.5.12: considered converting to track_buffer_sec: kept
        # as an update-call count — the real risk this parameter was meant to guard against,
        # a variable frame rate distorting how much real motion happened between calls, is
        # now handled directly by the Kalman filter's own dt-aware predict() below, so a
        # second wall-clock-based lifecycle knob would be redundant complexity, not a fix
        # for a real remaining gap; deferring track_buffer_sec is a deliberate decision, not
        # an oversight).
        #
        # frame_rate (Phase 2's declared-but-unused parameter) is REMOVED, not renamed: the
        # Kalman filter previously always advanced by one fixed nominal frame per predict()
        # regardless of real elapsed time. Task 3.5.11 replaced that with `dt` derived from
        # consecutive Detection2DArray header.stamp values (see
        # perception/tracking/byte_tracker.py), which is strictly more accurate than any
        # static configured frame rate and needs no parameter — a dropped frame or a
        # variable-rate stream now predicts the correct real elapsed motion automatically.
        self.declare_parameter("image_topic", "/camera/front/image_raw")
        self.declare_parameter("gmc", "none")  # "none" | "ecc" | "sparse_lk" — Phase 3.5 Task 3.5.21

        detections_topic = self.get_parameter("detections_topic").value
        tracks_topic = self.get_parameter("tracks_topic").value
        image_topic = self.get_parameter("image_topic").value
        gmc = self.get_parameter("gmc").value

        self.tracker = MultiObjectTracker(
            track_high_thresh=self.get_parameter("track_high_thresh").value,
            track_low_thresh=self.get_parameter("track_low_thresh").value,
            match_thresh=self.get_parameter("match_thresh").value,
            low_conf_match_thresh=self.get_parameter("low_conf_match_thresh").value,
            track_buffer=self.get_parameter("track_buffer").value,
        )

        self.motion_estimator = None
        self.bridge = None
        self._latest_image_gray = None
        self._latest_image_stamp = None
        self._prev_gray = None
        if gmc != "none":
            from perception.tracking.motion import build_motion_estimator

            self.motion_estimator = build_motion_estimator(gmc)
            self.bridge = CvBridge()
            self.image_subscription = self.create_subscription(
                Image, image_topic, self._on_image, STREAM_QOS
            )

        self.subscription = self.create_subscription(
            Detection2DArray, detections_topic, self._on_detections, STREAM_QOS
        )
        self.publisher = self.create_publisher(TrackedObject2DArray, tracks_topic, STREAM_QOS)

        self.get_logger().info(
            f"perception_tracker_node up: {detections_topic} -> {tracks_topic} "
            f"(track_high_thresh={self.get_parameter('track_high_thresh').value}, "
            f"track_low_thresh={self.get_parameter('track_low_thresh').value}, "
            f"track_buffer={self.get_parameter('track_buffer').value}, gmc={gmc})"
        )

    def _on_image(self, msg: Image):
        # Single-slot cache only (Task 3.5.22): always overwritten by the newest image,
        # never accumulated — matches the BEST_EFFORT/KEEP_LAST(1) QoS this whole pipeline
        # already uses, and bounds memory regardless of image or detection rate.
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self._latest_image_gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        self._latest_image_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)

    def _on_detections(self, msg: Detection2DArray):
        detections = detections_msg_to_detections(msg)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        global_motion = None
        if self.motion_estimator is not None:
            det_stamp_key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
            cur_gray = self._latest_image_gray if self._latest_image_stamp == det_stamp_key else None
            # No exact-stamp image match yet (image callback hasn't fired, or arrived out
            # of order) -> global_motion stays None, i.e. plain ByteTrack this frame. Never
            # waits/blocks for the image to show up.
            if cur_gray is not None and self._prev_gray is not None:
                exclude_boxes = [d.bbox_xyxy for d in detections]
                global_motion = self.motion_estimator.estimate(self._prev_gray, cur_gray, exclude_boxes=exclude_boxes)
            if cur_gray is not None:
                self._prev_gray = cur_gray

        tracks = self.tracker.update(detections, timestamp=stamp, global_motion=global_motion)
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
