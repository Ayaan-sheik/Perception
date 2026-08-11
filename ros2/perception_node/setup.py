from setuptools import find_packages, setup

package_name = "perception_node"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="AUV Perception",
    maintainer_email="ayaansheik332@gmail.com",
    description="YOLO11 AUV prop detector ROS 2 node (gate/buoy/bins/torpedo_board). NOT RUN in this environment — see README.md.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "detector_node = perception_node.detector_node:main",
        ],
    },
)
