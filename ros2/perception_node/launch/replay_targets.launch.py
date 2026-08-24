"""Runs the full Phase 3 pipeline end-to-end from a recorded video file:

    video file -> VideoReplayNode -> /camera/front/image_raw -> DetectorNode
        -> /perception/detections -> TrackerNode -> /perception/tracks
        (auv_perception_msgs/TrackedObject2DArray) -> TargetStateNode -> /perception/targets
        (auv_perception_msgs/Target2DArray)

Usage:
    ros2 launch perception_node replay_targets.launch.py \\
        video_path:=/workspace/videos/robosub_test_holdout.mp4

`video_path` has no default — it must always be supplied explicitly. See
replay_tracking.launch.py if you only want tracks without target-state management.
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

    tracker_node = Node(
        package="perception_node",
        executable="tracker_node",
        name="perception_tracker_node",
        output="screen",
        parameters=[
            {
                "detections_topic": LaunchConfiguration("detections_topic"),
                "tracks_topic": LaunchConfiguration("tracks_topic"),
                "track_high_thresh": LaunchConfiguration("track_high_thresh"),
                "track_low_thresh": LaunchConfiguration("track_low_thresh"),
                "match_thresh": LaunchConfiguration("match_thresh"),
                "low_conf_match_thresh": LaunchConfiguration("low_conf_match_thresh"),
                "track_buffer": LaunchConfiguration("track_buffer"),
                "frame_rate": LaunchConfiguration("frame_rate"),
            }
        ],
    )

    target_state_node = Node(
        package="perception_node",
        executable="target_state_node",
        name="perception_target_state_node",
        output="screen",
        parameters=[
            {
                "tracks_topic": LaunchConfiguration("tracks_topic"),
                "targets_topic": LaunchConfiguration("targets_topic"),
                "min_observations": LaunchConfiguration("min_observations"),
                "confirmation_window_sec": LaunchConfiguration("confirmation_window_sec"),
                "min_confidence": LaunchConfiguration("min_confidence"),
                "candidate_timeout_sec": LaunchConfiguration("candidate_timeout_sec"),
                "lost_timeout_sec": LaunchConfiguration("lost_timeout_sec"),
                "lost_retention_sec": LaunchConfiguration("lost_retention_sec"),
                "confidence_ema_alpha": LaunchConfiguration("confidence_ema_alpha"),
                "stale_check_period_sec": LaunchConfiguration("stale_check_period_sec"),
            }
        ],
    )

    return [replay_node, detector_node, tracker_node, target_state_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "video_path", description="Path to a video file to replay (required, no default)."
            ),
            DeclareLaunchArgument("image_topic", default_value="/camera/front/image_raw"),
            DeclareLaunchArgument("detections_topic", default_value="/perception/detections"),
            DeclareLaunchArgument("tracks_topic", default_value="/perception/tracks"),
            DeclareLaunchArgument("targets_topic", default_value="/perception/targets"),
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
            DeclareLaunchArgument(
                "conf_threshold",
                default_value="0.1",
                description="Lowered from Phase 1's 0.25 so TrackerNode's low-confidence "
                "recovery pass has detections to work with — see ../README.md.",
            ),
            DeclareLaunchArgument("imgsz", default_value="640"),
            DeclareLaunchArgument(
                "device", default_value="", description="'' lets ultralytics auto-select."
            ),
            DeclareLaunchArgument("track_high_thresh", default_value="0.5"),
            DeclareLaunchArgument("track_low_thresh", default_value="0.1"),
            DeclareLaunchArgument("match_thresh", default_value="0.2"),
            DeclareLaunchArgument("low_conf_match_thresh", default_value="0.5"),
            DeclareLaunchArgument("track_buffer", default_value="30"),
            DeclareLaunchArgument("frame_rate", default_value="30"),
            DeclareLaunchArgument("min_observations", default_value="3"),
            DeclareLaunchArgument("confirmation_window_sec", default_value="0.75"),
            DeclareLaunchArgument("min_confidence", default_value="0.3"),
            DeclareLaunchArgument("candidate_timeout_sec", default_value="0.75"),
            DeclareLaunchArgument("lost_timeout_sec", default_value="1.0"),
            DeclareLaunchArgument("lost_retention_sec", default_value="2.0"),
            DeclareLaunchArgument("confidence_ema_alpha", default_value="0.3"),
            DeclareLaunchArgument("stale_check_period_sec", default_value="0.25"),
            OpaqueFunction(function=_launch_setup),
        ]
    )
