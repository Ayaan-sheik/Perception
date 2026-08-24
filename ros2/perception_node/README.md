# AUV Perception ROS 2 Nodes — ROS2 EXECUTED AND VERIFIED

**Status: built, run, and tested inside a ROS 2 Humble container (`ros2/docker/`).** This is
not written-but-untested code — `colcon build`, `colcon test`, and a real end-to-end launch
against an actual RoboSub video have all been executed and their results are recorded below
(see "Runtime verification"). It has NOT been run on real ROS 2 hardware/robot. It implements
**temporally-validated 2D targets** and nothing past it — no mission-planner `LOCKED` state,
no stereo depth, no 3D localization — see "Explicitly not implemented" at the bottom. A
track ID means "the same observed object across frames," not "a known object in world
coordinates"; a CONFIRMED target means "persistently/confidently observed enough to trust,"
not "the mission planner selected this."

## What it does

```
video file -> VideoReplayNode -> sensor_msgs/Image -> DetectorNode -> vision_msgs/Detection2DArray
              (or a future camera driver, same topic/type)      (perception/detection/yolo_detector.py)
                                                                        │
                                                                        ▼
                                                                  TrackerNode
                                                        (perception/tracking/multi_object_tracker.py)
                                                                        │
                                                                        ▼
                                                    auv_perception_msgs/TrackedObject2DArray
                                                                        │
                                                                        ▼
                                                                TargetStateNode
                                                        (perception/targets/state_manager.py)
                                                                        │
                                                                        ▼
                                                       auv_perception_msgs/Target2DArray
```

- `perception_node/video_replay_node.py` — publishes frames from a recorded video file as
  `sensor_msgs/Image`, at the video's native FPS by default. A development/testing stand-in
  for a camera driver, not a camera driver itself — see "Camera abstraction" below.
- `perception_node/detector_node.py` — subscribes to `sensor_msgs/Image`, converts via
  `cv_bridge`, and runs the **shared** `perception.detection.yolo_detector.YoloDetector`
  (the same class `scripts/inference.py` and the test suite use — no duplicate YOLO
  implementation lives in this package). Publishes `vision_msgs/Detection2DArray` with
  class, confidence, 2D bbox (pixel space), and the source image's `header` (stamp +
  frame_id, preserved unchanged).
- `perception_node/tracker_node.py` (**new, Phase 2**) — subscribes to
  `vision_msgs/Detection2DArray`, converts to `perception.common.types.Detection[]`, runs
  the **shared** `perception.tracking.multi_object_tracker.MultiObjectTracker` (a custom,
  dependency-light ByteTrack implementation — see `reports/tracking_design_note.md` for why
  it was chosen over SORT/BoT-SORT/DeepSORT and why it's a standalone module rather than
  `ultralytics.YOLO(...).track()`), and publishes
  `auv_perception_msgs/TrackedObject2DArray` with persistent `track_id`, class, confidence,
  bbox, and lifecycle bookkeeping (age/hits/missed_frames). Contains no tracking algorithm
  of its own.
- `perception_node/target_state_node.py` (**new, Phase 3**) — subscribes to
  `auv_perception_msgs/TrackedObject2DArray`, converts to `perception.tracking.types.Track[]`,
  runs the **shared** `perception.targets.state_manager.TargetStateManager` (a time-based
  CANDIDATE/CONFIRMED/LOST state machine — see `perception/targets/state_manager.py`'s module
  docstring for the full design rationale and its documented interaction with Phase 2's
  tracking limitation), and publishes `auv_perception_msgs/Target2DArray`. Also runs a
  wall-clock timer (`stale_check_period_sec`) so state keeps aging correctly even if the
  upstream stream stops publishing entirely, not just on an empty message. Contains no
  target-state logic of its own.

None of these nodes implement a mission-planner `LOCKED` state, depth, or anything past
temporally-validated 2D targets — see the bottom of this file.

## ROS 2 environment

**Distro: ROS 2 Humble Hawksbill, Ubuntu 22.04, in a Docker container (`ros2/docker/`).**
Not installed on the host (CachyOS/Arch — not a Tier-1 ROS platform, and no official Arch
packages exist for ROS 2). Not Rolling: Humble is an LTS release (supported through May
2027), and — the deliberate reason for Humble specifically over the newer Jazzy LTS — the
eventual Jetson Orin NX deployment target runs JetPack 6.x, which ships an Ubuntu 22.04
userspace; matching the dev container's OS to the eventual deployment OS now avoids a
distro-migration surprise later.

```bash
cd ros2/docker
docker compose build          # ~5-10 min first time (ROS base image + CPU torch/ultralytics/scipy)
docker compose run --rm ros2 bash
```

The whole repo is bind-mounted at `/workspace` inside the container (see
`ros2/docker/docker-compose.yml`), so `models/`, `videos/`, and the `perception/` Python
package are all reachable at the same relative paths as on the host, and `PYTHONPATH`
includes `/workspace` so `import perception...` works without any path hacks.

**Dependency split** (documented in `package.xml` and `ros2/docker/Dockerfile`): ROS
dependencies (`rclpy`, `sensor_msgs`, `vision_msgs`, `auv_perception_msgs`, `cv_bridge`,
`python3-opencv`, `launch`/`launch_ros`) are declared in `package.xml` and resolvable via
`rosdep`. Python ML/tracking dependencies (`torch`, `ultralytics`, `scipy` — needed by the
shared `perception/detection/yolo_detector.py` and `perception/tracking/`) are **not** ROS
packages and are deliberately *not* declared there; they are provided by the container image
instead (installed straight into the system Python — see the Dockerfile comments for why a
venv doesn't work here, and for real dependency-resolution bugs found and fixed while
building this image: an `onnxslim`/`packaging` version mismatch breaking `colcon build`, a
NumPy 2.x/`cv_bridge` ABI mismatch pulled in transitively by `ultralytics`' own
`opencv-python` dependency, and — Phase 2 — `scipy~=1.17` (the host's pin) not existing for
this container's Python 3.10, requiring a separate `scipy~=1.15.3` pin here).

This image intentionally does **not** duplicate the full ML training/eval stack
(`requirements-perception.txt` has albumentations, roboflow, onnx, matplotlib, imagehash,
etc.) — only `torch`+`ultralytics`+`scipy` (CPU-only; no GPU passthrough plumbing in this
phase).

## Build & test

```bash
cd /workspace   # inside the container
colcon --log-base ros2/log build --base-paths ros2 --build-base ros2/build \
    --install-base ros2/install --symlink-install
source /opt/ros/humble/setup.bash
source ros2/install/setup.bash
colcon --log-base ros2/log test --base-paths ros2 --build-base ros2/build \
    --install-base ros2/install --event-handlers console_direct+
```

Builds both `auv_perception_msgs` (the custom message package) and `perception_node`.
`ros2/build/`, `ros2/install/`, `ros2/log/` are gitignored (regenerated, not source).

**Required package-specific fixes found while bringing this workspace up**:
- `perception_node/setup.cfg` redirects console_scripts installation from `bin/` to
  `lib/perception_node/` — the path `ros2 run`/`ros2 launch` actually search for
  executables (`bin/` alone is not enough; without this, both fail with "No executable
  found" / a libexec-directory error).
- `ros2/docker/entrypoint.sh` manually adds each built package's own install prefix to
  `AMENT_PREFIX_PATH` — the `colcon-ros`/`colcon-core` version pairing on this Humble apt
  snapshot does not actually generate the `ament_prefix_path` environment hook
  `ament_python` packages are supposed to get, so sourcing `install/setup.bash` alone left
  `ros2 pkg list`/`ros2 run`/`ros2 launch` unable to find either package. Also required
  when running `ros2 topic hz`/`ros2 topic echo` against the custom
  `auv_perception_msgs/msg/TrackedObject2DArray` type from a fresh shell — source both
  `/opt/ros/humble/setup.bash` **and** `ros2/install/setup.bash` (not just `AMENT_PREFIX_PATH`)
  or those commands report "message type is invalid".

## Running

```bash
# Detector only (once something else is publishing sensor_msgs/Image on image_topic):
ros2 launch perception_node detector.launch.py image_topic:=/camera/front/image_raw

# Phase 1 pipeline (detections only, no tracking):
ros2 launch perception_node replay_detector.launch.py \
    video_path:=/workspace/videos/robosub_test_holdout.mp4

# Phase 2 pipeline (full: replay + detector + tracker):
ros2 launch perception_node replay_tracking.launch.py \
    video_path:=/workspace/videos/robosub_test_holdout.mp4

# Phase 3 pipeline (full: replay + detector + tracker + target-state):
ros2 launch perception_node replay_targets.launch.py \
    video_path:=/workspace/videos/robosub_test_holdout.mp4
```

`weights_path` defaults to `models/best.pt` resolved relative to the `perception` package's
own location (never a hardcoded machine path); pass `weights_path:=/path/to/checkpoint.pt`
to override, or `weights_path:=auto` (the launch-file default) to keep that behavior.
`video_path` has no default in either replay launch file — it must always be supplied.

**`conf_threshold` default changed in Phase 2**: `0.1`, down from Phase 1's `0.25`. This is
deliberate — see "Confidence threshold interaction" below.

### Inspecting a running pipeline

```bash
ros2 node list
ros2 topic list
ros2 topic info /camera/front/image_raw
ros2 topic info /perception/detections
ros2 topic info /perception/tracks
ros2 topic hz /camera/front/image_raw
ros2 topic hz /perception/detections
ros2 topic hz /perception/tracks
ros2 topic echo /perception/detections --once
ros2 topic echo /perception/tracks --once
```

## Topics

| Topic | Type | Publisher | Subscriber | QoS |
|---|---|---|---|---|
| `/camera/front/image_raw` | `sensor_msgs/msg/Image` | `video_replay_node` (or a future camera driver) | `perception_detector_node` | best-effort, `KEEP_LAST` depth=1 |
| `/perception/detections` | `vision_msgs/msg/Detection2DArray` | `perception_detector_node` | `perception_tracker_node` | best-effort, `KEEP_LAST` depth=1 |
| `/perception/tracks` | `auv_perception_msgs/msg/TrackedObject2DArray` | `perception_tracker_node` | `perception_target_state_node` | best-effort, `KEEP_LAST` depth=1 |
| `/perception/targets` | `auv_perception_msgs/msg/Target2DArray` | `perception_target_state_node` | (none in this phase) | best-effort, `KEEP_LAST` depth=1 |

## Track message (`auv_perception_msgs/msg/TrackedObject2D`)

A custom message package (`ros2/auv_perception_msgs/`), not `vision_msgs/Detection2DArray`
reused — `Detection2DArray`'s `Detection2D.id` string field has no age/hit-count/
missed-frame bookkeeping and nothing distinguishes "this is a per-frame detection" from
"this is a persistent tracked identity." See `reports/tracking_design_note.md` for the full
rationale; fields (verified against the actual generated message via
`ros2 interface show auv_perception_msgs/msg/TrackedObject2D`):

```
std_msgs/Header header
int32 track_id
string class_name
float32 confidence      # of the detection last matched to this track, not a fabricated
                         # tracking-quality score
float32 center_x
float32 center_y
float32 width
float32 height
uint32 age               # frames since this track was created
uint32 hits               # frames actually matched to a detection
uint32 missed_frames      # frames since the last successful match (0 for anything reported —
                          # unmatched/TEMPORARILY_MISSED tracks aren't published, see below)
```

No depth, bearing, range, or XYZ fields — deliberately out of scope, see the message file's
own header comment.

## Target message (`auv_perception_msgs/msg/Target2D`, Phase 3)

A `Track` (above) is a short-term image-plane association that can fragment across only a
couple of missed frames. A `Target` is a temporally *validated* perception-level object,
produced by `perception_target_state_node` from a stream of `Track` observations over time —
see `perception/targets/state_manager.py` for the exact CANDIDATE → CONFIRMED → LOST rule.
`CONFIRMED` is a perception-confidence concept, **not** a mission concept — it is not the
same as a future mission-planner `LOCKED` state (not implemented).

```
std_msgs/Header header
uint8 CANDIDATE=0
uint8 CONFIRMED=1
uint8 LOST=2

int32 target_id            # state-manager identity, 1:1 with source_track_id this phase
int32 source_track_id      # the tracker identity this target's latest observation came from
string class_name
uint8 state

float32 confidence          # raw detector confidence of the latest matched observation
float32 smoothed_confidence # EMA of confidence over this target's observation history

float32 center_x
float32 center_y
float32 width
float32 height

builtin_interfaces/Time first_seen
builtin_interfaces/Time last_seen

uint32 observation_count
```

Still no depth/bearing/range/XYZ. `perception_target_state_node` publishes CANDIDATE,
CONFIRMED, and LOST targets — a CANDIDATE that expires before confirmation is removed
silently and never appears here as LOST (Task 3.9); a CONFIRMED target that stops being
observed is retained as LOST for `lost_retention_sec` so downstream consumers can
distinguish "existed recently, currently not visible" from "never existed" (Task 3.8).

## QoS / backpressure (Task 1.13/2.19)

All three topics use **best-effort reliability, `KEEP_LAST` history, depth=1**
(`STREAM_QOS` in every node module) rather than ROS's default reliable/depth-10 queue.
Rationale: for a live camera/detection/track stream, a stale message sitting in a growing
reliable queue is worse than an occasionally-dropped one. Verified for the full Phase 2
pipeline, not just asserted: running replay+detector+tracker together for ~40 continuous
seconds showed flat RSS across all three processes (video_replay_node ~189→189MB,
detector_node ~520→515MB, tracker_node ~103→103MB — no growth), and `/perception/tracks`
tracked `/perception/detections`' rate rather than falling progressively further behind it.

## Runtime verification (Phase 2 — actually executed, not merely built)

Video used: `videos/robosub_test_holdout.mp4` (real RoboSub pool-test footage, already in
this repo — gitignored/generated, not committed; see root `README.md`). 10 FPS native rate.

- `ros2 node list` → `/perception_detector_node`, `/perception_tracker_node`,
  `/video_replay_node` — all three up.
- `ros2 topic list -t` → all three topics present with the correct types (see table above).
- `ros2 topic echo /perception/tracks --once` → a real, valid track, e.g. `track_id: 468,
  class_name: buoy, confidence: 0.416, center: (416.7, 247.4), size: (464.0, 465.2), age: 3,
  hits: 3, missed_frames: 0`.
- **Tracker update() latency, isolated** (pure Python, no ROS overhead): mean **0.126 ms**,
  p95 0.144 ms, max 0.161 ms over 200 calls on a 2-detection frame — negligible next to the
  detector's ~78.5 ms/frame (Phase 1 measurement); the tracker is not the bottleneck.
- **Throughput**: `/perception/detections` ~5.2-5.6 Hz, `/perception/tracks` ~3.4-4.6 Hz
  measured over separate runs — variance here reflects the same host-CPU-contention effect
  documented in Phase 1 (this is a shared development laptop), not tracker overhead (see the
  isolated latency figure above).
- **Header propagation verified**: every echoed track's `header.stamp`/`frame_id` matched
  the upstream detection's, confirming timestamp/frame_id preservation holds through the
  full three-node chain, not just through the detector alone.

Do **not** read the 0.126 ms figure or either Hz figure as Jetson or dedicated-hardware
numbers — both are this specific dev laptop, this specific CPU-only container.

### Real replay evaluation — track persistence (Task 2.15/2.16)

Manually inspected via a subscriber logging every published track (frame index, track_id,
class, confidence) over ~20 seconds of continuous replay+detect+track. Full quantitative
numbers (offline, detector+tracker run directly against every video frame with no ROS
frame-drops) are in `reports/tracking_design_note.md`; summary:

- **87 unique track IDs created over 100 processed frames** (179 total detections at
  `conf>=0.1`), **mean track length 1.33 frames**.
- **Best observed sequence**: `track_id=79` (buoy), frames 68–77, **10 consecutive frames,
  0 ID switches**, as the camera closes in on the buoy (box grows from ~44×61px to
  ~496×383px while staying roughly centered — IoU-based association holds throughout).
- **Typical case**: most tracks last only 1-2 frames. Investigated, not accepted at face
  value: raw per-frame detections show real object/apparent-camera displacement routinely
  exceeding the detected box's own size between consecutive processed frames (e.g. a buoy
  box moving >100px vertically between two 0.1s-apart frames while itself being ~25px
  tall) — this video's camera motion is fast relative to its 10 FPS rate, and the pool
  appears to contain multiple buoys, so near-zero box overlap between consecutive frames is
  common. This is a genuine, measured limitation of plain IoU-based tracking **on this
  specific footage**, not a bug — the 13 synthetic unit tests
  (`tests/unit/test_tracking.py`, `test_tracking_stress.py`) all pass because they use
  proportional motion (a few percent of box size per frame), which is what IoU tracking is
  designed for.
- **Class-aware association verified on real footage**: 0 tracks ever changed class across
  the full run (matches the synthetic test's guarantee).
- **A real bug was found and fixed during this validation**: `match_thresh` was
  misinterpreted as a raw minimum-IoU threshold using the ByteTrack paper's cited value of
  0.8 as-is, when the paper's 0.8 is actually an IoU-*distance* threshold (≈IoU ≥ 0.2, not
  IoU ≥ 0.8). This produced near-total ID churn (mean track length 1.18 at the
  uncorrected default) before being caught by this exact real-video validation step — not
  by code review. See `reports/tracking_design_note.md` for the full account.

**No formal MOT metrics (MOTA/HOTA/IDF1) are claimed** — those require labeled ground-truth
track identities that don't exist for this footage. See "DATASET / SENSOR DATA ISSUE" below
for what would be needed and whether it's currently a blocker (it is not).

### Phase 3 — target-state real replay evaluation (Task 3.22)

Offline evaluation (`scripts/eval_target_state.py`, direct detector→tracker→target-state
calls against every video frame, no ROS/frame-drop confound — same rationale as the Phase 2
numbers above) over the same 100 frames of `videos/robosub_test_holdout.mp4`,
`conf_threshold=0.1`, default `TargetStateManager` parameters:

- **99 CANDIDATE targets created, 3 CONFIRMED (3.0% confirmation rate)**, 96
  expired/never-confirmed.
- **Mean time-to-confirm: 0.300s** (n=3) for the targets that did confirm.
- **TargetStateManager.update() latency: mean 0.0196 ms, p95 0.0324 ms, max 0.0452 ms**
  (n=100) — negligible, as expected for pure Python dict/dataclass bookkeeping with no
  numerical work.

This is the state machine working correctly on genuinely poor input, not a Phase 3 defect:
Phase 2 measured mean track length ≈1.33 frames on this footage (see above), and Phase 3's
default confirmation rule (`min_observations=3` within `confirmation_window_sec=0.75s`)
requires more persistence than most tracks here ever provide. The 3 targets that did confirm
did so quickly (0.3s) once a track was actually persistent enough — the logic itself is
sound; it is filtering, correctly, almost everything this specific tracker output offers it.
**Confirmation thresholds were deliberately not lowered to make this number look better** —
see `perception/targets/state_manager.py`'s Task 3.23 note. Fixing the low confirmation rate
on this footage means improving Phase 2's tracker (camera-motion compensation or ReID),
which is out of scope for Phase 3 by design — see "Tracking limitation interaction" in the
root `README.md` for the explicit recommendation this leads to.

**ROS end-to-end** (Phase 3 pipeline, `replay_targets.launch.py`, containerized, live for
~15s): `ros2 node list` showed all four nodes up
(`/video_replay_node`, `/perception_detector_node`, `/perception_tracker_node`,
`/perception_target_state_node`); `/perception/targets` carried real `Target2D` messages
(e.g. `target_id: 419, source_track_id: 350, class_name: gate, state: 0 (CANDIDATE),
confidence: 0.536, observation_count: 1`); measured rates: `/perception/detections` ~5.2-5.5
Hz, `/perception/tracks` ~4.2-4.7 Hz, `/perception/targets` ~10.2-10.9 Hz (higher than its
input rate because the `stale_check_period_sec=0.25s` wall-clock aging timer, Task 3.15,
publishes independently of new track messages — not backlog; each publish reflects current
state, nothing queues).

## Confidence threshold interaction (Task 2.18)

`DetectorNode`'s `conf_threshold` default is **0.1** in Phase 2 (down from Phase 1's 0.25).
Measured on `videos/robosub_test_holdout.mp4`: conf≥0.25 yields 141 detections over 100
frames; conf≥0.10 yields 179 (38 extra), clustered adjacent to already-detected instances of
the same class rather than scattered — consistent with genuine confidence dips ByteTrack's
low-confidence recovery stage is designed to exploit, not noise. `TrackerNode` applies its
own internal `track_high_thresh=0.5`/`track_low_thresh=0.1` split, so `/perception/tracks`
(not raw `/perception/detections`) is the topic downstream consumers should prefer. See
`reports/tracking_design_note.md` for the full measurement and reasoning.

## Camera abstraction (Task 1.14, unchanged in Phase 2)

`DetectorNode` only knows about `sensor_msgs/Image` on a configurable topic — it has no
knowledge of `video_replay_node` or any other publisher. Replacing the video replay with a
real ZED 2i driver later means only swapping which node publishes
`/camera/front/image_raw`; neither `detector_node.py` nor `tracker_node.py` change:

```
NOW:    video_replay_node -> /camera/front/image_raw -> detector_node -> tracker_node
LATER:  zed_camera_driver  -> /camera/front/image_raw -> detector_node -> tracker_node   (unchanged)
```

ZED integration itself (depth, stereo, the ZED SDK) is explicitly **not implemented**.

## Parameters

**`detector_node`**: `weights_path` (default: `models/best.pt`, resolved relative to the
`perception` package's own install location), `image_topic` (default
`/camera/front/image_raw`), `detections_topic` (default `/perception/detections`),
`conf_threshold` (default `0.1` — see above), `imgsz` (default `640`), `device` (default
`""` — lets ultralytics auto-select).

**`video_replay_node`**: `video_path` (required, no default), `image_topic` (default
`/camera/front/image_raw`), `frame_id` (default `front_camera_optical_frame`),
`publish_rate` (default `0.0` — use the video's own native FPS), `loop` (default `true`),
`start_frame` (default `0`).

**`tracker_node`** (new, Phase 2): `detections_topic` (default `/perception/detections`),
`tracks_topic` (default `/perception/tracks`), `track_high_thresh` (default `0.5`),
`track_low_thresh` (default `0.1`), `match_thresh` (default `0.2` — **minimum IoU**, not an
IoU-distance threshold, see `reports/tracking_design_note.md`), `low_conf_match_thresh`
(default `0.5`), `track_buffer` (default `30` — frames, not seconds; see "Timestamp
handling" below), `frame_rate` (default `30` — currently informational only, not used to
rescale the Kalman filter).

**`target_state_node`** (new, Phase 3): `tracks_topic` (default `/perception/tracks`),
`targets_topic` (default `/perception/targets`), `min_observations` (default `3`),
`confirmation_window_sec` (default `0.75`), `min_confidence` (default `0.3`),
`candidate_timeout_sec` (default `0.75`), `lost_timeout_sec` (default `1.0`),
`lost_retention_sec` (default `2.0`), `confidence_ema_alpha` (default `0.3`),
`stale_check_period_sec` (default `0.25` — how often a wall-clock timer ages state when no
new `/perception/tracks` message arrives at all; `0` disables the timer). All temporal
parameters are **seconds**, not frame counts — see "Timing" in
`perception/targets/state_manager.py`'s module docstring for why, and Task 3.5's rationale
against repeating `tracker_node`'s `track_buffer` frame-count mistake.

## Timestamp handling (Task 2.10)

Every published track's `header.stamp`/`frame_id` is copied unchanged from the
`Detection2DArray` message that produced it (verified in "Runtime verification" above).
`track_buffer` (the missed-frame tolerance before a track is dropped) counts **processed
`update()` calls, not wall-clock time** — `perception/tracking/kalman.py`'s Kalman filter is
a fixed one-step-per-`update()` model, so if the incoming detection rate varies (dropped
frames, variable replay rate — both observed in this project's own throughput measurements
above), the *effective* time tolerance of `track_buffer` scales with however fast messages
actually arrive, not with real elapsed seconds. The `frame_rate` parameter is exposed
per-node for future use in rescaling this, but is not currently wired into the Kalman model.

## Launch files

- `launch/detector.launch.py` — detector only, for use with an already-running image
  publisher (a real camera driver, or `video_replay_node` started separately).
- `launch/replay_detector.launch.py` — Phase 1 pipeline: `video_replay_node` +
  `detector_node`, no tracking. Unchanged, still works.
- `launch/replay_tracking.launch.py` (Phase 2) — `video_replay_node` + `detector_node` +
  `tracker_node`, `video_path` required.
- `launch/replay_targets.launch.py` (**new, Phase 3**) — the full pipeline:
  `video_replay_node` + `detector_node` + `tracker_node` + `target_state_node`,
  `video_path` required.

No launch file hardcodes a video path or a `/home/<user>/` path anywhere.

## Adding depth later (ZED 2i) — unchanged from Phase 1

The node graph is structured so 2D detection/tracking is fully decoupled from any downstream
3D processing. When ZED 2i depth becomes available: subscribe to the depth-aligned stream in
a *separate* node, look up depth at each track's bbox center using the *same* header
timestamp to time-align, and publish an augmented message carrying distance/bearing computed
from depth + camera intrinsics — not fabricated or assumed. Still not implemented, since
there is no depth source to test it against.

## Explicitly not implemented

A mission-planner `LOCKED` state (perception-confidence CONFIRMED is not the same as
"the mission planner intentionally selected this target"), stereo depth, 3D localization,
bearing/range, optical flow, visual odometry, IMU/pressure/altimeter integration, ESKF,
world model, TensorRT/Jetson deployment, ReID/appearance-based re-identification, camera-
motion compensation, cross-track-ID reassociation (see `perception/targets/state_manager.py`
for why). None of these exist anywhere in this package or in `perception/`.
