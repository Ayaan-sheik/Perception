"""
YOLO11 AUV prop detector ROS 2 node. NOT RUN in this environment (no ROS 2 installed on
this machine) — see ../README.md for status and install instructions.

Subscribes to a sensor_msgs/Image topic, runs the detector, publishes
vision_msgs/Detection2DArray with class, confidence, 2D bbox, and the source image's
timestamp. Does not publish depth/3D position — no depth source is wired up yet (see
README.md "Adding depth later").
"""

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class DetectorNode(Node):
    def __init__(self):
        super().__init__("perception_detector_node")

        self.declare_parameter("weights_path", "models/best.pt")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("imgsz", 640)

        weights_path = self.get_parameter("weights_path").value
        image_topic = self.get_parameter("image_topic").value
        detections_topic = self.get_parameter("detections_topic").value
        self.conf_threshold = self.get_parameter("conf_threshold").value
        self.imgsz = self.get_parameter("imgsz").value

        self.bridge = CvBridge()
        self.model, self.class_names = self._load_backend(weights_path)

        self.subscription = self.create_subscription(Image, image_topic, self._on_image, 10)
        self.publisher = self.create_publisher(Detection2DArray, detections_topic, 10)

        self.get_logger().info(
            f"perception_detector_node up: weights={weights_path} image_topic={image_topic} "
            f"-> {detections_topic}"
        )

    def _load_backend(self, weights_path):
        # PyTorch (.pt) backend by default. Swapping to ONNX/TensorRT for deployment just
        # means loading a different backend here — ultralytics' YOLO() class transparently
        # accepts .onnx/.engine paths too, so this same loader covers all three without a
        # separate code path.
        from ultralytics import YOLO

        model = YOLO(weights_path)
        return model, model.names

    def _on_image(self, msg: Image):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        results = self.model.predict(
            source=cv_image, conf=self.conf_threshold, imgsz=self.imgsz, verbose=False
        )[0]

        out = Detection2DArray()
        out.header = msg.header  # preserve the source image's timestamp/frame_id

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            det = Detection2D()
            det.header = msg.header
            det.bbox.center.position.x = (x1 + x2) / 2.0
            det.bbox.center.position.y = (y1 + y2) / 2.0
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.class_names[cls_id]
            hyp.hypothesis.score = conf
            det.results.append(hyp)

            out.detections.append(det)

        self.publisher.publish(out)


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
