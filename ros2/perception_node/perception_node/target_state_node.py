"""ROS 2 adapter around the shared perception.targets.state_manager.TargetStateManager.

Subscribes to auv_perception_msgs/TrackedObject2DArray, converts to
perception.tracking.types.Track[], calls the shared manager, converts the resulting
Target[] to auv_perception_msgs/Target2DArray, and publishes. Contains no target-state logic
of its own — that lives in perception/targets/, the same module
tests/unit/test_target_state.py exercises directly, without ROS.

Message clock vs node clock (Task 3.17): every TrackedObject2D carries a header.stamp set by
video_replay_node.py from `self.get_clock().now()` at publish time (see that file) — so in
this repo's actual pipeline, message timestamps and this node's own `self.get_clock().now()`
are the same wall clock, not two independently-drifting clocks. This node still distinguishes
the two uses deliberately: `_on_tracks` advances the manager using the *message* timestamp
(what was actually observed, and when), while `_age_timer_cb` advances it using the *node*
clock — the only way to detect and age out targets when the upstream stream stops publishing
entirely (detector/tracker/replay crashed, camera disconnected) rather than merely publishing
an empty TrackedObject2DArray. This node does not attempt any cross-machine/distributed clock
synchronization beyond that.
"""

import rclpy
from auv_perception_msgs.msg import Target2D, Target2DArray, TrackedObject2DArray
from builtin_interfaces.msg import Time as TimeMsg
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from std_msgs.msg import Header

from perception.targets.state_manager import TargetStateManager
from perception.targets.types import TargetState
from perception.tracking.types import Track

# Same real-time rationale as DetectorNode/TrackerNode's STREAM_QOS — a live perception
# stream should never build a backlog.
STREAM_QOS = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    history=QoSHistoryPolicy.KEEP_LAST,
    depth=1,
)

_STATE_TO_MSG = {
    TargetState.CANDIDATE: Target2D.CANDIDATE,
    TargetState.CONFIRMED: Target2D.CONFIRMED,
    TargetState.LOST: Target2D.LOST,
}


def tracks_msg_to_tracks(msg: TrackedObject2DArray) -> list[Track]:
    """auv_perception_msgs/TrackedObject2DArray -> perception.tracking.types.Track[].

    class_id has no numeric equivalent at this ROS boundary (TrackedObject2D only carries
    class_name) — same deliberate reuse-of-string-as-both-fields choice tracker_node.py's
    detections_msg_to_detections makes, since TargetStateManager only ever uses class_name
    for identity/consistency checks, never class_id.
    """
    out = []
    for t in msg.tracks:
        cx, cy, w, h = t.center_x, t.center_y, t.width, t.height
        xyxy = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        out.append(
            Track(
                track_id=t.track_id,
                class_id=t.class_name,
                class_name=t.class_name,
                confidence=t.confidence,
                bbox_xyxy=xyxy,
                state="ACTIVE",
                age=t.age,
                hits=t.hits,
                time_since_update=t.missed_frames,
            )
        )
    return out


def _sec_to_time_msg(sec: float) -> TimeMsg:
    out = TimeMsg()
    out.sec = int(sec)
    out.nanosec = int(round((sec - int(sec)) * 1e9))
    return out


def targets_to_msg(targets, header) -> Target2DArray:
    """Pure conversion: perception.targets.types.Target[] -> auv_perception_msgs/
    Target2DArray. Kept free of ROS node state so it's unit-testable without spinning a
    node."""
    out = Target2DArray()
    out.header = header

    for tgt in targets:
        x1, y1, x2, y2 = tgt.bbox_xyxy

        msg = Target2D()
        msg.header = header
        msg.target_id = tgt.target_id
        msg.source_track_id = tgt.source_track_id
        msg.class_name = tgt.class_name
        msg.state = _STATE_TO_MSG[tgt.state]
        msg.confidence = float(tgt.confidence)
        msg.smoothed_confidence = float(tgt.smoothed_confidence)
        msg.center_x = (x1 + x2) / 2.0
        msg.center_y = (y1 + y2) / 2.0
        msg.width = x2 - x1
        msg.height = y2 - y1
        msg.first_seen = _sec_to_time_msg(tgt.first_seen)
        msg.last_seen = _sec_to_time_msg(tgt.last_seen)
        msg.observation_count = tgt.observation_count

        out.targets.append(msg)

    return out


class TargetStateNode(Node):
    def __init__(self):
        super().__init__("perception_target_state_node")

        self.declare_parameter("tracks_topic", "/perception/tracks")
        self.declare_parameter("targets_topic", "/perception/targets")
        self.declare_parameter("min_observations", 3)
        self.declare_parameter("confirmation_window_sec", 0.75)
        self.declare_parameter("min_confidence", 0.3)
        self.declare_parameter("candidate_timeout_sec", 0.75)
        self.declare_parameter("lost_timeout_sec", 1.0)
        self.declare_parameter("lost_retention_sec", 2.0)
        self.declare_parameter("confidence_ema_alpha", 0.3)
        # How often to age state using the node clock when no new /perception/tracks
        # message arrives — the Task 3.17 "completely stopped upstream stream" case, as
        # opposed to an empty-but-still-arriving TrackedObject2DArray (handled directly in
        # _on_tracks). 0 disables the timer (state only ages on message arrival).
        self.declare_parameter("stale_check_period_sec", 0.25)

        tracks_topic = self.get_parameter("tracks_topic").value
        targets_topic = self.get_parameter("targets_topic").value

        self.manager = TargetStateManager(
            min_observations=self.get_parameter("min_observations").value,
            confirmation_window_sec=self.get_parameter("confirmation_window_sec").value,
            min_confidence=self.get_parameter("min_confidence").value,
            candidate_timeout_sec=self.get_parameter("candidate_timeout_sec").value,
            lost_timeout_sec=self.get_parameter("lost_timeout_sec").value,
            lost_retention_sec=self.get_parameter("lost_retention_sec").value,
            confidence_ema_alpha=self.get_parameter("confidence_ema_alpha").value,
        )

        self._frame_id = ""  # last-seen header.frame_id, reused for timer-driven publishes

        self.subscription = self.create_subscription(
            TrackedObject2DArray, tracks_topic, self._on_tracks, STREAM_QOS
        )
        self.publisher = self.create_publisher(Target2DArray, targets_topic, STREAM_QOS)

        stale_check_period_sec = self.get_parameter("stale_check_period_sec").value
        self._stale_timer = None
        if stale_check_period_sec and stale_check_period_sec > 0:
            self._stale_timer = self.create_timer(stale_check_period_sec, self._age_timer_cb)

        self.get_logger().info(
            f"perception_target_state_node up: {tracks_topic} -> {targets_topic} "
            f"(min_observations={self.get_parameter('min_observations').value}, "
            f"confirmation_window_sec={self.get_parameter('confirmation_window_sec').value}, "
            f"lost_timeout_sec={self.get_parameter('lost_timeout_sec').value}, "
            f"lost_retention_sec={self.get_parameter('lost_retention_sec').value})"
        )

    def _on_tracks(self, msg: TrackedObject2DArray):
        self._frame_id = msg.header.frame_id
        tracks = tracks_msg_to_tracks(msg)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        targets = self.manager.update(tracks, timestamp=stamp)
        self.publisher.publish(targets_to_msg(targets, msg.header))

    def _age_timer_cb(self):
        now = self.get_clock().now()
        stamp = now.nanoseconds * 1e-9
        targets = self.manager.update([], timestamp=stamp)

        out_header = Header()
        out_header.stamp = now.to_msg()
        out_header.frame_id = self._frame_id
        self.publisher.publish(targets_to_msg(targets, out_header))


def main(args=None):
    rclpy.init(args=args)
    node = TargetStateNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
