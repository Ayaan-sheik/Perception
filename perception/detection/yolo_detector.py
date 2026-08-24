"""Stable YOLO11 detector wrapper — the single place that loads a checkpoint and runs
inference. `ros2_ws` nodes, `scripts/inference.py`-style tooling, and tests should all go
through this class rather than each calling `ultralytics.YOLO` directly, so there is one
inference code path instead of duplicated logic (per the standing rule against
duplicated ROS/non-ROS inference implementations).

Deliberately has no ROS imports — must stay importable in a plain Python venv and inside
a ROS2 workspace's Python alike.
"""

from pathlib import Path

from perception.common.types import Detection


class YoloDetector:
    def __init__(self, weights_path: str | Path, device: str | None = None):
        from ultralytics import YOLO  # imported here, not at module level, so this module

        # stays importable even where ultralytics isn't installed yet (e.g. static checks).
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"weights not found: {weights_path}")

        self.model = YOLO(str(weights_path))
        if device is not None:
            self.model.to(device)
        self.class_names: dict[int, str] = self.model.names

    def predict(
        self,
        frame,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
        timestamp: float | None = None,
    ) -> list[Detection]:
        """frame: a numpy BGR/RGB array (as ultralytics accepts), a file path, or anything
        else `ultralytics.YOLO.predict(source=...)` accepts."""
        results = self.model.predict(
            source=frame, conf=conf, iou=iou, imgsz=imgsz, verbose=False
        )[0]

        detections = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.class_names[cls_id],
                    confidence=float(box.conf[0]),
                    bbox_xyxy=(x1, y1, x2, y2),
                    timestamp=timestamp,
                )
            )
        return detections
