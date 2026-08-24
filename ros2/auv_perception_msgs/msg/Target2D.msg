# A single temporally-validated 2D target, as produced by perception_node's
# TargetStateNode from a stream of TrackedObject2D observations.
#
# Target != Track: a track_id is a short-term image-plane association (see
# TrackedObject2D.msg) that can fragment across only a couple of missed frames. A target
# only exists here because its source track_id was observed persistently/confidently enough
# over time — see perception/targets/state_manager.py for the exact rule. CONFIRMED here is
# a perception-confidence concept, NOT a mission concept — it is NOT the same as a future
# mission-planner LOCKED state ("the mission planner intentionally selected this target"),
# which does not exist yet.
#
# No depth, bearing, range, or XYZ here — see perception/targets/types.py.

std_msgs/Header header

uint8 CANDIDATE=0
uint8 CONFIRMED=1
uint8 LOST=2

int32 target_id
# The tracker identity (TrackedObject2D.track_id) this target's most recent observation
# came from. A target's identity does NOT survive a source_track_id change (Phase 3 does
# not reassociate across tracker ID changes) — see state_manager.py's module docstring.
int32 source_track_id

string class_name
uint8 state

# Detector confidence of the most recent matched observation (raw, unsmoothed).
float32 confidence
# EMA of confidence over this target's observation history.
float32 smoothed_confidence

# 2D bounding box, pixel space, image-plane axis-aligned (same center+size convention as
# TrackedObject2D.msg).
float32 center_x
float32 center_y
float32 width
float32 height

builtin_interfaces/Time first_seen
builtin_interfaces/Time last_seen

uint32 observation_count
