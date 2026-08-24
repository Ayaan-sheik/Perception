"""Shared data types for the perception stack. No ROS, no ultralytics — plain dataclasses
so this module is importable everywhere (detector wrapper, ROS2 node, tests) without
pulling in either dependency."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2), pixel space
    timestamp: float | None = None
