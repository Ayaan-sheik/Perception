# ROS 2 development/runtime environment for perception_node.
#
# Distro choice: ROS 2 Humble Hawksbill (Ubuntu 22.04), not Rolling and not the newer Jazzy
# LTS. Reasoning: the eventual deployment target for this project is a Jetson Orin NX, and
# NVIDIA JetPack 6.x (the current Orin NX SDK line) ships an Ubuntu 22.04 userspace — Humble
# is the ROS 2 distro built for and supported on that OS. Matching the dev container to the
# eventual deployment OS now avoids a distro-migration surprise later. Humble is also an LTS
# release (supported through May 2027), unlike Rolling which tracks unstable ROS core APIs.
#
# This image intentionally does NOT duplicate the full ML training/eval stack
# (requirements-perception.txt has albumentations, roboflow, onnx, matplotlib, seaborn,
# imagehash, etc. — none of that is needed to *run* the detector). Only what
# perception/detection/yolo_detector.py and perception/tracking/ actually import at
# runtime is installed here: torch (CPU-only — no GPU passthrough plumbing in this phase,
# see README), numpy, ultralytics, and scipy (Hungarian assignment for tracking). cv_bridge/
# OpenCV come from the ROS apt packages, not pip.
#
# Installed straight into the system Python (no venv): colcon generates each ROS node's
# console_scripts entry point with a shebang pointing at the system interpreter
# (`/usr/bin/python3`), so a venv's site-packages would silently not be on sys.path when
# running via `ros2 run`. Ubuntu 22.04's system pip does not enforce PEP 668
# (externally-managed-environment), so this is a supported install path here, not a hack.

FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-colcon-common-extensions \
        python3-rosdep \
        python3-pip \
        python3-pytest \
        python3-opencv \
        ros-humble-cv-bridge \
        ros-humble-vision-msgs \
        ros-humble-sensor-msgs-py \
        ros-humble-launch-testing \
        ros-humble-launch-testing-ament-cmake \
    && rm -rf /var/lib/apt/lists/* \
    && (rosdep init || true)

# torch and torchvision MUST come from the same index/build together — ultralytics
# depends on torchvision (for NMS) and, left unpinned, pip resolves it from default PyPI
# with a CUDA build that's ABI-incompatible with the CPU-only torch installed here,
# failing at import with `RuntimeError: operator torchvision::nms does not exist`.
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --no-cache-dir "ultralytics~=8.4"

# scipy: used by perception/tracking/byte_tracker.py (Hungarian assignment, Phase 2).
# Small, mature, standard for robotics stacks — not a heavyweight addition.
# Pinned to ~=1.15, not host's ~=1.17 (requirements-perception.txt) — this container's
# Python is 3.10 (ROS 2 Humble's system interpreter), and scipy>=1.16 dropped 3.10 support;
# 1.15.3 is the newest version with a 3.10 wheel available.
RUN pip3 install --no-cache-dir "scipy~=1.15.3"

# ultralytics pulls in its own `opencv-python` wheel (built against NumPy 2.x) as a
# transitive dependency, which silently shadows the apt `python3-opencv` package (pip
# installs into /usr/local/lib/python3.10/dist-packages, which precedes apt's
# /usr/lib/python3/dist-packages on sys.path) and upgrades system NumPy to 2.x in the
# process. The apt `ros-humble-cv-bridge` C extension was compiled against NumPy 1.x and
# fails at import with `AttributeError: _ARRAY_API not found` under NumPy 2.x. Removing the
# redundant pip opencv-python wheel (falling back to apt's python3-opencv, the version
# actually validated against this cv_bridge build) and re-pinning numpy<2 fixes both
# `import cv2` and `import cv_bridge` — verified working together after this line.
RUN pip3 uninstall -y opencv-python \
    && pip3 install --no-cache-dir "numpy<2"

# torch/ultralytics pull in a newer setuptools (78.x) as a transitive build dependency,
# which is incompatible with the system's older `packaging` (21.3, from apt) —
# ament_python's colcon build fails with
# `canonicalize_version() got an unexpected keyword argument 'strip_trailing_zero'`
# because setuptools 78.x's metadata code calls a packaging>=23.1-only API. Pinning
# setuptools back to Ubuntu 22.04's stock version restores the pairing colcon/ament_python
# expect. This does not affect torch/ultralytics at runtime — they only need setuptools at
# their own install time, which has already happened above. (pip will print a dependency
# warning here; it is a pip-metadata warning about torch's *build*-time requirement, not a
# runtime error — verified by a successful colcon build immediately after this line.)
RUN pip3 install --no-cache-dir "setuptools==59.6.0"

# Final guard: re-assert the matched CPU-build torch/torchvision pair. The numpy<2 re-pin
# above can make pip's resolver silently swap torchvision for a build from the default
# index (still versioned identically, e.g. "0.28.0" instead of "0.28.0+cpu") that is ABI-
# incompatible with the CPU-only torch installed here, failing at *runtime* import with
# `RuntimeError: operator torchvision::nms does not exist` — reproduced and confirmed
# during development of this image. --force-reinstall --no-deps from the same cpu index
# guarantees the matched pair wins regardless of what happened in the steps above.
RUN pip3 install --no-cache-dir --force-reinstall --no-deps torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

ENV PYTHONPATH="/workspace:${PYTHONPATH}"
ENV ROS_WORKSPACE=/workspace/ros2

WORKDIR /workspace

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
