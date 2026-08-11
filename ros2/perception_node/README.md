# AUV Perception ROS 2 Node — NOT RUN

**Status: written, not installed, not run, not tested.** This machine (CachyOS/Arch) has no
ROS 2 installation and no official Arch packages exist for it — installing it would
require a from-source build or a RoboStack/conda environment, which was out of scope for
this pass. This package is real, reviewable code, structured the way it would need to be
to drop into a ROS 2 Jazzy/Humble workspace, but it has never been executed or import-
checked against an actual `rclpy`.

## What it does

`perception_node/detector_node.py`:

```
sensor_msgs/Image (camera topic)
        │
        ▼
  YOLO11 detector (PyTorch .pt, or ONNX/TensorRT if configured)
        │
        ▼
  vision_msgs/Detection2DArray  (class, confidence, 2D bbox, header.stamp)
```

Each detection carries **class, confidence, bounding box (2D, pixel space), and the
source image's timestamp** — the minimum set the task spec required. It does **not**
publish 3D position/distance/bearing: no depth source (e.g. ZED 2i depth stream) is wired
up anywhere in this repo yet, and pretending otherwise would misrepresent what the system
can currently do. See "Adding depth later" below for how this is meant to extend.

## Install (when ROS 2 is available)

```bash
# Requires a working ROS 2 (Jazzy or Humble) workspace with rclpy, sensor_msgs, vision_msgs.
cd ~/ros2_ws/src
ln -s /path/to/AUV/ros2/perception_node .
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select perception_node
source install/setup.bash

ros2 run perception_node detector_node \
    --ros-args \
    -p weights_path:=/path/to/models/best.pt \
    -p image_topic:=/camera/image_raw \
    -p conf_threshold:=0.25
```

The node's Python dependencies (`ultralytics`, `torch`, `opencv-python`) must be
importable from whatever Python environment `ros2 run` uses — either install them into the
ROS 2 workspace's Python, or point `weights_path` at an ONNX/TensorRT export and swap the
inference backend (see `detector_node.py::_load_backend`) to onnxruntime, which has a
lighter dependency footprint than full PyTorch.

## Adding depth later (ZED 2i)

The node is structured so the detector (image → 2D detections) is fully decoupled from any
downstream 3D processing. When ZED 2i depth becomes available:

1. Subscribe to the ZED depth-aligned point cloud or depth image topic in a *separate*
   node (or an added callback here) — do not couple it into the detector's forward pass.
2. For each published `Detection2D`, look up the depth at the bbox center (or a
   median/robust estimate over the bbox) from the depth image, using the *same* header
   timestamp to time-align.
3. Publish an augmented message (custom `Detection2DArrayWithRange` or similar) carrying
   distance/bearing, computed from depth + camera intrinsics — not fabricated or assumed.

This is intentionally not implemented now, since there is no depth source to test it
against — building it untested against fabricated depth data would violate the "no fake
results" rule this project follows.
