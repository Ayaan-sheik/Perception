"""Detector-only launch — for use once a real image publisher (a camera driver, or
video_replay_node started separately) is already publishing sensor_msgs/Image on
image_topic. Does not start a video replay node itself; see replay_detector.launch.py for
the combined video+detector pipeline.

Usage:
    ros2 launch perception_node detector.launch.py \\
        image_topic:=/camera/front/image_raw conf_threshold:=0.25
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    weights_path = LaunchConfiguration("weights_path").perform(context)

    parameters = {
        "image_topic": LaunchConfiguration("image_topic"),
        "detections_topic": LaunchConfiguration("detections_topic"),
        "conf_threshold": LaunchConfiguration("conf_threshold"),
        "imgsz": LaunchConfiguration("imgsz"),
        "device": LaunchConfiguration("device"),
    }
    # "auto" (the default) means: don't override weights_path at all, so DetectorNode
    # computes its own repo-relative default (models/best.pt) instead of this launch file
    # hardcoding a path.
    if weights_path != "auto":
        parameters["weights_path"] = weights_path

    detector_node = Node(
        package="perception_node",
        executable="detector_node",
        name="perception_detector_node",
        output="screen",
        parameters=[parameters],
    )
    return [detector_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "weights_path",
                default_value="auto",
                description="Path to a .pt/.onnx checkpoint, or 'auto' to use "
                "DetectorNode's own repo-relative default (models/best.pt).",
            ),
            DeclareLaunchArgument("image_topic", default_value="/camera/front/image_raw"),
            DeclareLaunchArgument("detections_topic", default_value="/perception/detections"),
            DeclareLaunchArgument("conf_threshold", default_value="0.25"),
            DeclareLaunchArgument("imgsz", default_value="640"),
            DeclareLaunchArgument(
                "device", default_value="", description="'' lets ultralytics auto-select."
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
