cmake_minimum_required(VERSION 2.8.3)
project(my_apriltag)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  cv_bridge
  message_generation
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs sensor_msgs cv_bridge message_runtime
)

catkin_install_python(PROGRAMS
  scripts/apriltag_detector.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
