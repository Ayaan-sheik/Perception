cmake_minimum_required(VERSION 3.8)
project(auv_perception_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TrackedObject2D.msg"
  "msg/TrackedObject2DArray.msg"
  "msg/Target2D.msg"
  "msg/Target2DArray.msg"
  DEPENDENCIES std_msgs builtin_interfaces
)

ament_package()
