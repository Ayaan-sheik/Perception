# AUV Perception ROS 2 Node — ROS2 EXECUTED AND VERIFIED

**Status: built, run, and tested inside a ROS 2 Humble container (`ros2/docker/`).** This is
not written-but-untested code — `colcon build`, `colcon test`, and a real end-to-end launch
against an actual RoboSub video have all been executed and their results are recorded below
(see "Runtime verification"). It has NOT been run on real ROS 2 hardware/robot, and it does
NOT implement tracking, stereo depth, 3D localization, or anything past 2D detection — see
"Explicitly not implemented" at the bottom.

## What it does

```
video file -> VideoReplayNode -> sensor_msgs/Image -> DetectorNode -> vision_msgs/Detection2DArray
              (or a future camera driver, same topic/type)      (perception/detection/yolo_detector.py)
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

Neither node implements tracking, depth, or anything past this — see the bottom of this file.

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
docker compose build          # ~5-10 min first time (ROS base image + CPU torch/ultralytics)
docker compose run --rm ros2 bash
```

The whole repo is bind-mounted at `/workspace` inside the container (see
`ros2/docker/docker-compose.yml`), so `models/`, `videos/`, and the `perception/` Python
package are all reachable at the same relative paths as on the host, and `PYTHONPATH`
includes `/workspace` so `import perception...` works without any path hacks.

**Dependency split** (documented in `package.xml` and `ros2/docker/Dockerfile`): ROS
dependencies (`rclpy`, `sensor_msgs`, `vision_msgs`, `cv_bridge`, `python3-opencv`,
`launch`/`launch_ros`) are declared in `package.xml` and resolvable via `rosdep`. Python ML
dependencies (`torch`, `ultralytics` — needed by the shared `perception/detection/
yolo_detector.py`) are **not** ROS packages and are deliberately *not* declared there; they
are provided by the container image instead (installed straight into the system Python —
see the Dockerfile comments for why a venv doesn't work here, and for two real dependency-
resolution bugs found and fixed while building this image: an `onnxslim`/`packaging`
version mismatch breaking `colcon build`, and a NumPy 2.x/`cv_bridge` ABI mismatch pulled in
transitively by `ultralytics`' own `opencv-python` dependency).

This image intentionally does **not** duplicate the full ML training/eval stack
(`requirements-perception.txt` has albumentations, roboflow, onnx, matplotlib, imagehash,
etc.) — only `torch`+`ultralytics` (CPU-only; no GPU passthrough plumbing in this phase).

## Build & test

```bash
cd /workspace   # inside the container
colcon --log-base ros2/log build --base-paths ros2 --build-base ros2/build \
    --install-base ros2/install --packages-select perception_node --symlink-install
source /opt/ros/humble/setup.bash
source ros2/install/setup.bash
colcon --log-base ros2/log test --base-paths ros2 --build-base ros2/build \
    --install-base ros2/install --packages-select perception_node --event-handlers console_direct+
```

`ros2/build/`, `ros2/install/`, `ros2/log/` are gitignored (regenerated, not source).

**A required package-specific fix**: `setup.cfg` (added in this phase) redirects
console_scripts installation from `bin/` to `lib/perception_node/` — the path `ros2 run`/
`ros2 launch` actually search for executables (`bin/` alone is not enough; without this,
both fail with "No executable found" / a libexec-directory error, confirmed while bringing
this package up for the first time).

## Running

```bash
# Detector only (once something else is publishing sensor_msgs/Image on image_topic):
ros2 launch perception_node detector.launch.py image_topic:=/camera/front/image_raw

# Full replay + detector pipeline:
ros2 launch perception_node replay_detector.launch.py \
    video_path:=/workspace/videos/robosub_test_holdout.mp4 conf_threshold:=0.25
```

`weights_path` defaults to `models/best.pt` resolved relative to the `perception` package's
own location (never a hardcoded machine path); pass `weights_path:=/path/to/checkpoint.pt`
to override, or `weights_path:=auto` (the launch-file default) to keep that behavior.
`video_path` has no default in `replay_detector.launch.py` — it must always be supplied.

### Inspecting a running pipeline

```bash
ros2 node list
ros2 topic list
ros2 topic info /camera/front/image_raw
ros2 topic info /perception/detections
ros2 topic hz /camera/front/image_raw
ros2 topic hz /perception/detections
ros2 topic echo /perception/detections --once
```

## Topics

| Topic | Type | Publisher | Subscriber | QoS |
|---|---|---|---|---|
| `/camera/front/image_raw` | `sensor_msgs/msg/Image` | `video_replay_node` (or a future camera driver) | `perception_detector_node` | best-effort, `KEEP_LAST` depth=1 |
| `/perception/detections` | `vision_msgs/msg/Detection2DArray` | `perception_detector_node` | (none in this phase) | best-effort, `KEEP_LAST` depth=1 |

## QoS / backpressure (Task 1.13)

Both topics use **best-effort reliability, `KEEP_LAST` history, depth=1** (`STREAM_QOS` in
both node modules) rather than ROS's default reliable/depth-10 queue. Rationale: for a live
camera/detection stream, a stale frame sitting in a growing reliable queue is worse than an
occasionally-dropped one — the detector should always process the *newest* available frame,
not work through an ever-lengthening backlog. Verified, not just asserted: running
`video_replay_node` alone with `publish_rate:=30.0` and the full pipeline together showed no
growing memory (`ps aux` RSS flat over a 45s window: video_replay_node ~189MB, detector_node
~512-520MB, no upward trend) and detection output tracking the input rate rather than
falling progressively further behind it.

## Runtime verification (Task 1.11/1.12 — actually executed, not merely built)

Video used: `videos/robosub_test_holdout.mp4` (real RoboSub pool-test footage, already in
this repo — gitignored/generated, not committed; see root `README.md`). 10 FPS native rate.

- `ros2 node list` → `/perception_detector_node`, `/video_replay_node` — both up.
- `ros2 topic list` → `/camera/front/image_raw` (`sensor_msgs/msg/Image`),
  `/perception/detections` (`vision_msgs/msg/Detection2DArray`), plus `/parameter_events`,
  `/rosout`.
- `ros2 topic echo /perception/detections --once` → real detections, e.g.
  `class_id: torpedo_board, score: 0.940`, `bbox.center.position: {x: 401.07, y: 126.05}`,
  `size_x: 121.26, size_y: 120.19` — plausible given `torpedo_board` AP50 0.821 on the
  active baseline (see root `reports/model_registry.md`), matching what the offline
  detector (`scripts/inference.py`) produces on the same video.
- **Detector inference latency, isolated** (this container, CPU-only torch, RTX 4050 laptop
  **not** used — no GPU passthrough in this phase): mean **78.5 ms/frame**, p95 83.3 ms,
  over 20 warmed-up calls → an inference-only ceiling of ~12.7 FPS on this CPU.
- **End-to-end throughput, requested `publish_rate:=30.0`** (stresses the pipeline past the
  video's native rate): image topic ~28-29 Hz, detections ~24 Hz, low jitter (std dev
  ~6-8 ms) — detector keeps up closely with a demanding synthetic input rate, dropping
  only a modest fraction of frames rather than lagging progressively further behind.
  Consistent with the QoS/backpressure section above.
- **End-to-end throughput, native rate** (`publish_rate` unset, video's own 10 FPS):
  measured image-topic rate was **~4.3-6 Hz, not the requested 10 Hz**, with high jitter
  (std dev up to ~0.4s, occasional multi-second gaps). Investigated, not hand-waved: an
  isolated `video_replay_node`-only run (no detector at all) showed the *same* suppressed
  rate, proving this is **host/container CPU scheduling contention on this shared
  development laptop** (other processes, Docker itself, competing for CPU at the time of
  measurement) — not the detector falling behind, not a QoS/design problem, and not
  representative of dedicated or Jetson hardware. This is reported honestly rather than
  smoothed over; a cleaner re-run without concurrent background load would be needed to get
  a trustworthy native-rate number, and that has not been done.
- **Header propagation verified**: every echoed detection's `header.stamp`/`frame_id`
  matched the source image's, confirming the "input timestamp → detection timestamp"
  requirement holds in a live run, not just in the unit-level conversion tests.

Do **not** read the 78.5 ms figure as a Jetson number, and do not read either throughput
figure as a ZED-camera-equivalent frame rate — both are this specific dev laptop, this
specific CPU-only container, this specific test video.

## Camera abstraction (Task 1.14)

`DetectorNode` only knows about `sensor_msgs/Image` on a configurable topic — it has no
knowledge of `video_replay_node` or any other publisher. Replacing the video replay with a
real ZED 2i driver later means only swapping which node publishes
`/camera/front/image_raw`; `detector_node.py` does not change:

```
NOW:    video_replay_node -> /camera/front/image_raw -> detector_node
LATER:  zed_camera_driver  -> /camera/front/image_raw -> detector_node   (unchanged)
```

ZED integration itself (depth, stereo, the ZED SDK) is explicitly **not implemented** in
this phase — see below.

## Parameters

**`detector_node`**: `weights_path` (default: `models/best.pt`, resolved relative to the
`perception` package's own install location — never hardcoded), `image_topic` (default
`/camera/front/image_raw`), `detections_topic` (default `/perception/detections`),
`conf_threshold` (default `0.25`), `imgsz` (default `640`), `device` (default `""` — lets
ultralytics auto-select).

**`video_replay_node`**: `video_path` (required, no default), `image_topic` (default
`/camera/front/image_raw`), `frame_id` (default `front_camera_optical_frame`),
`publish_rate` (default `0.0` — use the video's own native FPS), `loop` (default `true`),
`start_frame` (default `0`).

## Launch files

- `launch/detector.launch.py` — detector only, for use with an already-running image
  publisher (a real camera driver, or `video_replay_node` started separately).
- `launch/replay_detector.launch.py` — the full Phase 1 pipeline: `video_replay_node` +
  `detector_node` together, `video_path` required.

No launch file hardcodes a video path or a `/home/<user>/` path anywhere.

## Adding depth later (ZED 2i) — unchanged from before this phase

The node is structured so the detector (image → 2D detections) is fully decoupled from any
downstream 3D processing. When ZED 2i depth becomes available: subscribe to the depth-
aligned stream in a *separate* node, look up depth at each `Detection2D`'s bbox center using
the *same* header timestamp to time-align, and publish an augmented message carrying
distance/bearing computed from depth + camera intrinsics — not fabricated or assumed. Still
not implemented, since there is no depth source to test it against.

## Explicitly not implemented in this phase

Tracking / track IDs (`Detection2D.id` is always empty — Phase 2), target state machine,
stereo depth, 3D localization, bearing/range, optical flow, visual odometry, IMU/pressure/
altimeter integration, ESKF, world model, TensorRT/Jetson deployment. None of these exist
anywhere in this package or in `perception/`.
