# Phase 2 Tracking Design Note

## Tracker choice: ByteTrack (custom, dependency-light implementation)

Evaluated against this project's stated requirements (4 simple RoboSub classes, rigid
targets, single forward camera, small target counts, underwater contrast changes, eventual
Jetson Orin NX deployment, no ReID requirement yet, brief occlusion, moving camera):

| | SORT | ByteTrack | BoT-SORT |
|---|---|---|---|
| Core association | IoU + Kalman, high-conf only | IoU + Kalman, high-conf **and** low-conf (2-stage) | IoU + Kalman + optional ReID + camera-motion compensation |
| ReID / appearance embedding | No | No | Optional, adds a second neural network pass |
| Fits "no ReID requirement yet" | Yes | Yes | Only if ReID disabled — then it's just BoT-SORT's IoU+CMC path |
| Recovers through brief low-confidence dips | No — a dip below the single confidence threshold is treated as a miss, only recoverable via a fresh (new-ID) detection later | **Yes** — low-confidence detections get a second association pass against tracks that missed the high-confidence stage, recovering the *same* track_id | Yes, inherits ByteTrack's 2-stage association |
| Extra runtime cost vs. SORT | baseline | ~negligible (same Kalman/IoU machinery, one extra cheap association pass) | Camera-motion compensation (image registration) adds real per-frame cost; ReID adds a second model inference entirely |
| Jetson-lightweight | Yes | Yes | Only with ReID/CMC disabled — at that point it isn't meaningfully different from ByteTrack |

**Selected: ByteTrack**, specifically for the 2-stage confidence recovery — this project's own
`reports/deployment_benchmark.md` and this note's own measurement (below) show real,
non-trivial confidence dips near true positives (see Task 2.18), and ByteTrack is the
simplest tracker in this comparison that has a principled mechanism for recovering through
them without inventing appearance-based ReID we have no evidence we need. **SORT rejected**
because it would silently discard exactly those recoverable low-confidence detections.
**BoT-SORT rejected** because its two headline features over ByteTrack — ReID and camera-
motion compensation — are both explicitly out of scope here: ReID per the task's own "no
ReID requirement yet," and CMC is a real per-frame cost this project has no evidence
justifies yet (would need to be motivated by a measured problem, not adopted preemptively).
**DeepSORT was not seriously considered** — it requires an appearance embedding network by
design (there's no way to use it without one), which is the exact scope creep this note
avoids for BoT-SORT and more so for DeepSORT.

Implementation note: not `ultralytics.YOLO(...).track()` and not the `bytetrack`/`boxmot`
PyPI package — a small, dependency-light implementation
(`perception/tracking/byte_tracker.py`, ~200 lines, numpy + scipy only) was written instead,
so that detection and tracking stay two independently-testable, independently-swappable
modules per this project's stated architecture (`perception/detection/` vs.
`perception/tracking/`), and so the tracker never re-invokes YOLO (see "Integration
strategy" below).

## Integration strategy: separate ROS node, consuming `/perception/detections`

`TrackerNode` subscribes to the *existing* `vision_msgs/Detection2DArray` topic that
`DetectorNode` already publishes — it never touches YOLO, never re-runs inference, and could
be swapped for a totally different tracking algorithm without `DetectorNode` changing at
all. This was chosen over `ultralytics.YOLO(...).track()` specifically because the latter
couples tracking to a single ultralytics-native inference call, which is incompatible with
this project's existing ROS graph (`DetectorNode` already publishes a message, and Ultralytics'
`.track()` wants to own the whole predict-loop) and would silently duplicate the detector
inference this project has previously and deliberately eliminated (see Phase 1: the
detector adapter itself was refactored specifically to remove a second Ultralytics call
inside the ROS node).

## Confidence threshold interaction (Task 2.18)

Measured on `videos/robosub_test_holdout.mp4` (100 frames, `models/best.pt`):

```
conf >= 0.25 (Phase 1 default): 141 detections total
conf >= 0.10                  : 179 detections total (38 extra, ~27% more)
```

The 38 extra low-confidence (0.10–0.25) detections cluster adjacent to already-detected
instances of the same class in nearby frames (e.g. `gate` at frames 40–43, `torpedo_board`
at 53–54, `buoy` at 75–77) rather than being scattered noise — consistent with genuine
confidence dips near true positives, exactly what ByteTrack's low-confidence recovery stage
is designed to exploit.

**Decision**: `DetectorNode`'s `conf_threshold` default is lowered to **0.1** for Phase 2
(from Phase 1's 0.25). `/perception/detections` is therefore noisier per-message than in
Phase 1 — this is intentional. `TrackerNode` applies its own internal
`track_high_thresh=0.5` / `track_low_thresh=0.1` split so only detections that survive
association (directly, or via the low-confidence recovery stage) ever appear on
`/perception/tracks`; that topic, not raw detections, is the one downstream consumers
should prefer.

## A real bug found and fixed during validation: `match_thresh` semantics

The ByteTrack paper's commonly-cited `match_thresh=0.8` is an **IoU-distance** threshold —
a match is accepted if `1 - IoU <= 0.8`, i.e. **IoU >= 0.2**. An earlier version of
`perception/tracking/byte_tracker.py` used `match_thresh` as a literal minimum IoU (accept
only if `IoU >= match_thresh`), so passing the paper's "standard" value of 0.8 there meant
requiring near-perfect frame-to-frame box overlap — far stricter than the paper intends.

This was caught empirically, not by code review: running the full replay→detector→tracker
pipeline against real footage showed track IDs churning almost every frame (mean track
length ~1.18 frames over 100 processed frames, 99 unique track IDs from 179 detections).
Lowering the effective threshold (by testing directly, offline, without ROS) confirmed the
bug — even IoU >= 0.05 only improved mean length to ~1.59, meaning most consecutive
processed frames simply had near-zero box overlap for the *same* physical object.

**Fix**: `match_thresh`/`low_conf_match_thresh` are now explicitly documented as minimum-IoU
thresholds, with corrected defaults of **0.2** / **0.5** (matching the paper's actual
intended leniency under this codebase's semantics, not its literal cited number). See
`perception/tracking/byte_tracker.py`'s `ByteTracker.__init__` docstring.

## A real, measured limitation this fix does NOT solve

Even with corrected thresholds, `videos/robosub_test_holdout.mp4` still shows short average
track persistence: **87 unique track IDs, mean length 1.33 frames** over 100 processed
frames. This is a **genuine limitation of plain IoU+Kalman tracking on this specific
footage**, not a remaining bug — this video's camera pans very fast relative to its ~10 FPS
frame rate (frequently >100px of apparent per-frame displacement on <60px-wide boxes, i.e.
displacement exceeding the object's own size), and the pool appears to contain multiple
buoys in view, so "no overlap at all between consecutive frames" is common and not
threshold-fixable — IoU >= 0.05 barely helped. The tracker's synthetic unit tests (Task
2.13, `tests/unit/test_tracking.py`) all pass because they use *proportional* motion (a few
percent of box size per frame), which is what IoU-based tracking is designed for.

**Where it does work well** on this same video: track_id=79 (buoy) persisted correctly for
10 consecutive frames (68–77) as the camera closed in on it — the box grows from ~44×61px to
~496×383px but stays centered enough for IoU-based association to hold at every step, with
zero ID switches. This is the clearest real success case found by manual inspection (see
`ros2/perception_node/README.md` "Real replay evaluation" for the full sequence and more
examples).

**What would improve this, out of scope for Phase 2**: camera-motion compensation (part of
BoT-SORT, deliberately rejected above as premature) would directly address the
fast-camera-pan case; a higher native frame rate would reduce inter-frame displacement
proportionally. Neither is implemented here — this is reported as a real, characterized
limitation, not silently worked around.
