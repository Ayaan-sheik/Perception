"""Core (non-ROS) target-state-manager tests — Task 3.18. All synthetic, deterministic
Track[] streams driven by explicit timestamps; no rclpy, no video, no real model/tracker.
"""

from perception.targets.state_manager import TargetStateManager
from perception.targets.types import TargetState
from perception.tracking.types import Track


def _track(track_id, class_name="gate", xyxy=(100.0, 50.0, 160.0, 90.0), conf=0.9):
    return Track(
        track_id=track_id,
        class_id=0,
        class_name=class_name,
        confidence=conf,
        bbox_xyxy=xyxy,
        state="ACTIVE",
        age=1,
        hits=1,
        time_since_update=0,
    )


def _by_track_id(targets, track_id):
    matches = [t for t in targets if t.source_track_id == track_id]
    assert len(matches) == 1, f"expected exactly one target for track_id={track_id}, got {matches}"
    return matches[0]


# --- Test 1: one-frame false positive ----------------------------------------------------

def test_one_frame_false_positive_expires_without_confirming():
    manager = TargetStateManager(candidate_timeout_sec=0.5)

    targets = manager.update([_track(1)], timestamp=0.0)
    assert len(targets) == 1
    assert targets[0].state == TargetState.CANDIDATE

    # track vanishes immediately; keep aging with empty updates past candidate_timeout_sec
    targets = manager.update([], timestamp=0.2)
    assert len(targets) == 1
    assert targets[0].state == TargetState.CANDIDATE

    targets = manager.update([], timestamp=0.6)
    assert targets == []  # expired, never CONFIRMED, never emitted as LOST


# --- Test 2: persistent target confirms ---------------------------------------------------

def test_persistent_target_confirms():
    manager = TargetStateManager(min_observations=3, confirmation_window_sec=0.75)

    t = manager.update([_track(1)], timestamp=0.0)
    assert _by_track_id(t, 1).state == TargetState.CANDIDATE

    t = manager.update([_track(1)], timestamp=0.1)
    assert _by_track_id(t, 1).state == TargetState.CANDIDATE

    t = manager.update([_track(1)], timestamp=0.2)
    assert _by_track_id(t, 1).state == TargetState.CONFIRMED


# --- Test 3: candidate timeout (insufficient observations within window) -----------------

def test_candidate_expires_when_observations_too_sparse_for_window():
    manager = TargetStateManager(
        min_observations=3, confirmation_window_sec=0.3, candidate_timeout_sec=0.4
    )

    manager.update([_track(1)], timestamp=0.0)
    # second observation arrives, but well outside the confirmation window
    t = manager.update([_track(1)], timestamp=1.0)
    assert _by_track_id(t, 1).state == TargetState.CANDIDATE  # only 2 observations, can't confirm

    t = manager.update([], timestamp=1.5)
    assert t == []  # expired: no observation within candidate_timeout_sec of last_seen=1.0


# --- Test 4: temporary miss on a confirmed target -----------------------------------------

def test_confirmed_target_survives_temporary_miss():
    manager = TargetStateManager(
        min_observations=2, confirmation_window_sec=0.5, lost_timeout_sec=1.0
    )
    manager.update([_track(1)], timestamp=0.0)
    t = manager.update([_track(1)], timestamp=0.1)
    assert _by_track_id(t, 1).state == TargetState.CONFIRMED

    t = manager.update([], timestamp=0.5)  # briefly missing, well under lost_timeout_sec
    assert _by_track_id(t, 1).state == TargetState.CONFIRMED


# --- Test 5: lost transition ---------------------------------------------------------------

def test_confirmed_target_transitions_to_lost_after_timeout():
    manager = TargetStateManager(
        min_observations=2, confirmation_window_sec=0.5, lost_timeout_sec=1.0
    )
    manager.update([_track(1)], timestamp=0.0)
    manager.update([_track(1)], timestamp=0.1)

    t = manager.update([], timestamp=1.2)  # 1.1s since last_seen > lost_timeout_sec
    assert _by_track_id(t, 1).state == TargetState.LOST


# --- Test 6: lost retention ------------------------------------------------------------------

def test_lost_target_removed_after_retention_expires():
    manager = TargetStateManager(
        min_observations=2,
        confirmation_window_sec=0.5,
        lost_timeout_sec=1.0,
        lost_retention_sec=1.0,
    )
    manager.update([_track(1)], timestamp=0.0)
    manager.update([_track(1)], timestamp=0.1)

    t = manager.update([], timestamp=1.2)
    assert _by_track_id(t, 1).state == TargetState.LOST

    t = manager.update([], timestamp=1.9)
    assert _by_track_id(t, 1).state == TargetState.LOST  # still within retention

    t = manager.update([], timestamp=2.3)  # 2.2s since last_seen > 1.0 + 1.0
    assert t == []


# --- Test 7: irregular timestamps -----------------------------------------------------------

def test_irregular_timestamps_still_confirm_by_elapsed_time_not_call_count():
    manager = TargetStateManager(min_observations=3, confirmation_window_sec=0.75)

    timestamps = [0.00, 0.03, 0.22, 0.28, 0.90]
    states = []
    for ts in timestamps:
        result = manager.update([_track(1)], timestamp=ts)
        states.append(_by_track_id(result, 1).state)

    # 3rd observation (t=0.22) is within confirmation_window_sec=0.75 of first_seen=0.00,
    # so it confirms there; the 5th observation (t=0.90) is a distractor showing a much
    # later, evenly-spaced-looking call does not retroactively un-confirm anything.
    assert states[0] == TargetState.CANDIDATE
    assert states[1] == TargetState.CANDIDATE
    assert states[2] == TargetState.CONFIRMED
    assert states[3] == TargetState.CONFIRMED
    assert states[4] == TargetState.CONFIRMED


# --- Test 8: confidence smoothing -----------------------------------------------------------

def test_confidence_ema_matches_exact_formula():
    manager = TargetStateManager(confidence_ema_alpha=0.5, min_observations=100)

    t = manager.update([_track(1, conf=0.4)], timestamp=0.0)
    assert _by_track_id(t, 1).smoothed_confidence == 0.4  # seeded from first observation

    t = manager.update([_track(1, conf=0.8)], timestamp=0.1)
    # 0.5 * 0.8 + 0.5 * 0.4 = 0.6
    assert abs(_by_track_id(t, 1).smoothed_confidence - 0.6) < 1e-9

    t = manager.update([_track(1, conf=0.2)], timestamp=0.2)
    # 0.5 * 0.2 + 0.5 * 0.6 = 0.4
    assert abs(_by_track_id(t, 1).smoothed_confidence - 0.4) < 1e-9


# --- Test 9: class mismatch on the same track_id --------------------------------------------

def test_class_mismatch_observation_rejected_not_merged():
    manager = TargetStateManager()

    t = manager.update([_track(1, class_name="gate")], timestamp=0.0)
    original = _by_track_id(t, 1)
    assert original.class_name == "gate"

    # same track_id, incompatible class (should never happen upstream — see
    # state_manager.py's Task 3.11 handling) must not silently relabel the target.
    t = manager.update([_track(1, class_name="buoy")], timestamp=0.1)
    after = _by_track_id(t, 1)
    assert after.class_name == "gate"
    assert after.observation_count == original.observation_count  # rejected, not counted
    assert after.consecutive_misses == 1


# --- Test 10: two independent targets --------------------------------------------------------

def test_two_targets_evolve_independently():
    manager = TargetStateManager(min_observations=2, confirmation_window_sec=0.5)

    manager.update([_track(1, class_name="gate"), _track(2, class_name="buoy")], timestamp=0.0)
    t = manager.update([_track(1, class_name="gate")], timestamp=0.1)  # only track 1 seen again

    gate_target = _by_track_id(t, 1)
    buoy_target = _by_track_id(t, 2)
    assert gate_target.state == TargetState.CONFIRMED
    assert buoy_target.state == TargetState.CANDIDATE
    assert buoy_target.consecutive_misses == 1
    assert gate_target.target_id != buoy_target.target_id


# --- Test 11: track disappears before confirmation --------------------------------------------

def test_track_disappearing_before_confirmation_does_not_create_lost_target():
    manager = TargetStateManager(
        min_observations=5, confirmation_window_sec=1.0, candidate_timeout_sec=0.3
    )
    manager.update([_track(1)], timestamp=0.0)
    manager.update([_track(1)], timestamp=0.1)

    t = manager.update([], timestamp=0.5)  # > candidate_timeout_sec since last_seen=0.1
    assert t == []  # removed silently — never observed as LOST


# --- Test 12: empty update ages existing state -------------------------------------------------

def test_empty_update_ages_existing_targets():
    manager = TargetStateManager(
        min_observations=2, confirmation_window_sec=0.5, lost_timeout_sec=0.5
    )
    manager.update([_track(1)], timestamp=0.0)
    manager.update([_track(1)], timestamp=0.1)

    t = manager.update([], timestamp=0.2)
    assert _by_track_id(t, 1).state == TargetState.CONFIRMED
    assert _by_track_id(t, 1).consecutive_misses == 1

    t = manager.update([], timestamp=0.8)  # > lost_timeout_sec since last_seen=0.1
    assert _by_track_id(t, 1).state == TargetState.LOST


# --- Task 3.19: upstream track ID fragmentation is NOT reassociated ----------------------------

def test_track_id_change_creates_a_new_target_not_a_merge():
    """Phase 3 does NOT reassociate across tracker ID changes — see state_manager.py's
    module docstring. World-object reassociation across a track_id change would require
    appearance/3D information this phase does not have; that is an explicit, acceptable
    limitation, not a bug."""
    manager = TargetStateManager(min_observations=2, confirmation_window_sec=0.5)

    manager.update([_track(7)], timestamp=0.0)
    t = manager.update([_track(7)], timestamp=0.1)
    track_7_target_id = _by_track_id(t, 7).target_id
    assert _by_track_id(t, 7).state == TargetState.CONFIRMED

    # track 7 replaced by track 15 (same physical object, upstream ID fragmentation)
    t = manager.update([_track(15)], timestamp=0.2)

    track_15_target = _by_track_id(t, 15)
    assert track_15_target.state == TargetState.CANDIDATE  # brand-new lifecycle
    assert track_15_target.target_id != track_7_target_id

    # track 7's target is still tracked independently (aging toward LOST, not merged away)
    track_7_target = _by_track_id(t, 7)
    assert track_7_target.target_id == track_7_target_id
    assert track_7_target.state == TargetState.CONFIRMED
    assert track_7_target.consecutive_misses == 1


# --- Recovery: same track_id reappearing after LOST restores CONFIRMED -------------------------

def test_same_track_id_reappearing_after_lost_restores_confirmed():
    manager = TargetStateManager(
        min_observations=2, confirmation_window_sec=0.5, lost_timeout_sec=0.3, lost_retention_sec=1.0
    )
    manager.update([_track(1)], timestamp=0.0)
    manager.update([_track(1)], timestamp=0.1)

    t = manager.update([], timestamp=0.5)
    assert _by_track_id(t, 1).state == TargetState.LOST

    t = manager.update([_track(1)], timestamp=0.6)  # same track_id recurs
    restored = _by_track_id(t, 1)
    assert restored.state == TargetState.CONFIRMED
    assert restored.target_id == t[0].target_id  # identity preserved, not a new target
