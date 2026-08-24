import os
from glob import glob

from setuptools import find_packages, setup

package_name = "perception_node"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AUV Perception",
    maintainer_email="ayaansheik332@gmail.com",
    description="YOLO11 AUV prop detector + ByteTrack tracker + video replay ROS 2 nodes (gate/buoy/bins/torpedo_board). See README.md.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "detector_node = perception_node.detector_node:main",
            "tracker_node = perception_node.tracker_node:main",
            "target_state_node = perception_node.target_state_node:main",
            "video_replay_node = perception_node.video_replay_node:main",
        ],
    },
)
