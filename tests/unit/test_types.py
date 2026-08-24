"""Unit tests for the shared Detection type — no ultralytics/ROS required, should always run."""

import pytest

from perception.common.types import Detection


def test_detection_construction_and_fields():
    det = Detection(
        class_id=2,
        class_name="bins",
        confidence=0.42,
        bbox_xyxy=(10.0, 20.0, 30.0, 40.0),
        timestamp=1234.5,
    )
    assert det.class_id == 2
    assert det.class_name == "bins"
    assert det.confidence == 0.42
    assert det.bbox_xyxy == (10.0, 20.0, 30.0, 40.0)
    assert det.timestamp == 1234.5


def test_detection_timestamp_defaults_to_none():
    det = Detection(class_id=0, class_name="gate", confidence=0.9, bbox_xyxy=(0.0, 0.0, 1.0, 1.0))
    assert det.timestamp is None


def test_detection_is_frozen():
    det = Detection(class_id=0, class_name="gate", confidence=0.9, bbox_xyxy=(0.0, 0.0, 1.0, 1.0))
    with pytest.raises(AttributeError):
        det.confidence = 0.1
