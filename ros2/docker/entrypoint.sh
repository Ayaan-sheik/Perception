#!/usr/bin/env bash
# Sources ROS 2 + the perception_node workspace overlay (if already built) before running
# whatever command was passed to `docker run`/`docker compose run`.
set -e

source /opt/ros/humble/setup.bash

if [ -f /workspace/ros2/install/setup.bash ]; then
    source /workspace/ros2/install/setup.bash

    # Workaround for a colcon-ros/colcon-core version mismatch on this ROS 2 Humble apt
    # snapshot: colcon_ros.task.ament_python.build.AmentPythonBuildTask is supposed to
    # generate an `ament_prefix_path` environment hook for every ament_python package (so
    # sourcing install/setup.bash adds it to AMENT_PREFIX_PATH), but that hook is not
    # actually produced by `colcon build` here — verified by inspecting the built package's
    # share/<pkg>/hook/ contents (path/pythonpath/pythonscriptspath hooks exist,
    # ament_prefix_path does not) — so `ros2 pkg list`/`ros2 run`/`ros2 launch` silently
    # cannot find any package built into ros2/install without this. Add each built
    # package's own prefix directly rather than depend on that hook.
    for pkg_dir in /workspace/ros2/install/*/; do
        pkg_dir="${pkg_dir%/}"
        if [ -d "$pkg_dir/share/ament_index/resource_index/packages" ]; then
            case ":${AMENT_PREFIX_PATH}:" in
                *":${pkg_dir}:"*) ;;  # already present
                *) export AMENT_PREFIX_PATH="${pkg_dir}:${AMENT_PREFIX_PATH}" ;;
            esac
        fi
    done
fi

exec "$@"
