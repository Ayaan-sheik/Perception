# All tracks reported for one frame's TrackerNode.update() call. Only currently-ACTIVE
# tracks are included (see perception/tracking/types.py:TrackState) — a track that's
# TEMPORARILY_MISSED this frame simply doesn't appear here, it is not reported with a
# stale/predicted box.

std_msgs/Header header
TrackedObject2D[] tracks
