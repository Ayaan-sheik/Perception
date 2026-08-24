# All targets reported for one TargetStateNode.update() call. Includes CANDIDATE, CONFIRMED,
# and LOST targets currently retained by the state manager (LOST targets are retained for a
# limited period — see perception/targets/state_manager.py's lost_retention_sec — so
# downstream consumers can distinguish "existed recently, currently not visible" from "never
# existed"). A CANDIDATE that expires before confirmation is simply removed and never
# appears here as LOST (see Target2D.msg).

std_msgs/Header header
Target2D[] targets
