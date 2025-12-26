cmake_minimum_required(VERSION 3.0.2)
project(limo_new)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  cv_bridge
  geometry_msgs
  move_base_msgs
  moveit_commander
  rospy
  sensor_msgs
  std_msgs
  tf
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS actionlib cv_bridge geometry_msgs move_base_msgs moveit_commander rospy sensor_msgs std_msgs tf
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

# 安装入口脚本（放在 src/）
catkin_install_python(PROGRAMS
  src/main.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# 安装 Python 模块（可选，便于 install-space）
install(DIRECTORY src/limo_new/
  DESTINATION ${CATKIN_PACKAGE_PYTHON_DESTINATION}/limo_new
  FILES_MATCHING PATTERN "*.py"
  PATTERN "__pycache__" EXCLUDE
)
