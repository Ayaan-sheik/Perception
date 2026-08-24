"""Runs the full Phase 1 pipeline end-to-end from a recorded video file:

    video file -> VideoReplayNode -> /camera/front/image_raw -> DetectorNode
        -> /perception/detections (vision_msgs/Detection2DArray)

Usage:
    ros2 launch perception_node replay_detector.launch.py \\
        video_path:=/workspace/videos/robosub_test_holdout.mp4

`video_path` has no default — it must always be supplied explicitly (never hardcode a
test-video path into the package itself).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_setup(context, *args, **kwargs):
    weights_path = LaunchConfiguration("weights_path").perform(context)

    detector_parameters = {
        "image_topic": LaunchConfiguration("image_topic"),
        "detections_topic": LaunchConfiguration("detections_topic"),
        "conf_threshold": LaunchConfiguration("conf_threshold"),
        "imgsz": LaunchConfiguration("imgsz"),
        "device": LaunchConfiguration("device"),
    }
    if weights_path != "auto":
        detector_parameters["weights_path"] = weights_path

    replay_node = Node(
        package="perception_node",
        executable="video_replay_node",
        name="video_replay_node",
        output="screen",
        parameters=[
            {
                "video_path": LaunchConfiguration("video_path"),
                "image_topic": LaunchConfiguration("image_topic"),
                "frame_id": LaunchConfiguration("frame_id"),
                "publish_rate": LaunchConfiguration("publish_rate"),
                "loop": LaunchConfiguration("loop"),
                "start_frame": LaunchConfiguration("start_frame"),
            }
        ],
    )

    detector_node = Node(
        package="perception_node",
        executable="detector_node",
        name="perception_detector_node",
        output="screen",
        parameters=[detector_parameters],
    )

    return [replay_node, detector_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "video_path", description="Path to a video file to replay (required, no default)."
            ),
            DeclareLaunchArgument("image_topic", default_value="/camera/front/image_raw"),
            DeclareLaunchArgument("detections_topic", default_value="/perception/detections"),
            DeclareLaunchArgument("frame_id", default_value="front_camera_optical_frame"),
            DeclareLaunchArgument(
                "publish_rate", default_value="0.0", description="0.0 -> use the video's native FPS."
            ),
            DeclareLaunchArgument("loop", default_value="true"),
            DeclareLaunchArgument("start_frame", default_value="0"),
            DeclareLaunchArgument(
                "weights_path",
                default_value="auto",
                description="Path to a .pt/.onnx checkpoint, or 'auto' to use "
                "DetectorNode's own repo-relative default (models/best.pt).",
            ),
            DeclareLaunchArgument("conf_threshold", default_value="0.25"),
            DeclareLaunchArgument("imgsz", default_value="640"),
            DeclareLaunchArgument(
                "device", default_value="", description="'' lets ultralytics auto-select."
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
