# A single persistent 2D track, as produced by perception_node's TrackerNode.
#
# A track_id means "the same observed object across frames" — it does NOT mean a known
# object in world coordinates. No depth, bearing, range, or XYZ here; those belong to a
# later phase's higher-level target message, once stereo/localization actually exist.

std_msgs/Header header

int32 track_id
string class_name
# Confidence of the detection last matched to this track (not a fabricated
# tracking-quality score) — unchanged from the last frame this track was actually matched.
float32 confidence

# 2D bounding box, pixel space, image-plane axis-aligned (matches vision_msgs/BoundingBox2D
# center+size convention rather than corner points, for consistency with
# /perception/detections).
float32 center_x
float32 center_y
float32 width
float32 height

# Track lifecycle bookkeeping (Phase 2 temporal identity only — see
# perception/tracking/types.py:TrackState; unrelated to a later Phase 3
# CANDIDATE/CONFIRMED/LOCKED mission-confidence state machine).
uint32 age
uint32 hits
uint32 missed_frames
