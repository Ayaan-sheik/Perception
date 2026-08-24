"""ROS 2 adapter around the shared perception.detection.yolo_detector.YoloDetector.

Subscribes to a sensor_msgs/Image topic, converts to a numpy BGR frame via cv_bridge, runs
the shared detector, and republishes vision_msgs/Detection2DArray (class, confidence, 2D
bbox, source image's header). Contains no YOLO/ML implementation of its own — that lives in
perception/detection/yolo_detector.py, the same module scripts/inference.py and the test
suite use, so there is exactly one inference code path.

Publishes 2D detections only. No depth/3D position/tracking is implemented here — see
../README.md for what this node does and does not do, and why.
"""

from pathlib import Path

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from perception.detection.yolo_detector import YoloDetector

# Sensor-data-style QoS: best-effort, depth=1. A live camera/detection stream should never
# build an ever-growing backlog — if the detector falls behind the publish rate, dropping
# the stale frame and processing the newest one is the right behavior for a real-time
# perception pipeline, not queuing every frame for eventual (increasingly late) processing.
# See README.md "Queue/backpressure behavior" for the measured effect of this choice.
STREAM_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)


def default_weights_path() -> str:
    """Resolves to <repo_root>/models/best.pt from perception's own install location —
    never hardcodes a machine-specific path. Works whether `perception` is imported from
    the host .venv-perception checkout or the ros2 container's /workspace mount, since both
    put the actual repo root two directories above perception/__init__.py."""
    import perception

    repo_root = Path(perception.__file__).resolve().parent.parent
    return str(repo_root / "models" / "best.pt")


def detections_to_msg(detections, header) -> Detection2DArray:
    """Pure conversion: perception.common.types.Detection[] -> vision_msgs/Detection2DArray.
    Kept free of ROS node state (no `self`) so it's unit-testable without spinning a node.
    Schema verified against the installed vision_msgs (`ros2 interface show
    vision_msgs/msg/Detection2D`) — bbox.center is vision_msgs/Pose2D (position.x/y + theta),
    not geometry_msgs/Pose, and ObjectHypothesis.class_id is a string.
    """
    out = Detection2DArray()
    out.header = header

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy

        msg = Detection2D()
        msg.header = header
        msg.bbox.center.position.x = (x1 + x2) / 2.0
        msg.bbox.center.position.y = (y1 + y2) / 2.0
        msg.bbox.size_x = x2 - x1
        msg.bbox.size_y = y2 - y1

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = det.class_name
        hyp.hypothesis.score = float(det.confidence)
        msg.results.append(hyp)

        out.detections.append(msg)

    return out


class DetectorNode(Node):
    def __init__(self):
        super().__init__("perception_detector_node")

        self.declare_parameter("weights_path", default_weights_path())
        self.declare_parameter("image_topic", "/camera/front/image_raw")
        self.declare_parameter("detections_topic", "/perception/detections")
        # Lowered from Phase 1's 0.25 (see Task 2.18 in the Phase 2 plan / this repo's
        # tracking design note): ByteTrack's whole advantage over a plain IoU tracker is a
        # second association pass using *low*-confidence detections to recover a track
        # through a brief confidence dip (underwater contrast change, partial occlusion)
        # instead of only ever seeing a fresh, unrelated high-confidence detection later.
        # Filtering at 0.25 here would silently throw those away before TrackerNode ever
        # sees them. Measured on videos/robosub_test_holdout.mp4 (100 frames): conf=0.25
        # yields 141 detections; conf=0.1 yields 179 (38 extra, ~27% more) — mostly
        # clustered in frames adjacent to already-detected instances of the same class
        # (e.g. gate at frames 40-43, torpedo_board at 53-54, buoy at 75-77), consistent
        # with genuine confidence dips rather than unrelated noise. /perception/detections
        # is therefore noisier at this threshold than in Phase 1; /perception/tracks (the
        # tracker's output) is the curated, identity-persistent topic downstream consumers
        # should prefer — see ros2/perception_node/README.md.
        self.declare_parameter("conf_threshold", 0.1)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("device", "")  # "" -> let ultralytics auto-select

        weights_path = self.get_parameter("weights_path").value
        image_topic = self.get_parameter("image_topic").value
        detections_topic = self.get_parameter("detections_topic").value
        self.conf_threshold = self.get_parameter("conf_threshold").value
        self.imgsz = self.get_parameter("imgsz").value
        device = self.get_parameter("device").value or None

        self.bridge = CvBridge()
        self.detector = YoloDetector(weights_path, device=device)

        self.subscription = self.create_subscription(
            Image, image_topic, self._on_image, STREAM_QOS
        )
        self.publisher = self.create_publisher(Detection2DArray, detections_topic, STREAM_QOS)

        self.get_logger().info(
            f"perception_detector_node up: weights={weights_path} classes={list(self.detector.class_names.values())} "
            f"image_topic={image_topic} -> {detections_topic}"
        )

    def _on_image(self, msg: Image):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        detections = self.detector.predict(
            cv_image, conf=self.conf_threshold, imgsz=self.imgsz
        )

        self.publisher.publish(detections_to_msg(detections, msg.header))


def main(args=None):
    rclpy.init(args=args)
    node = DetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
