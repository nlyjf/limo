#!/bin/bash

# 颜色输出
GREEN='\033[0;32m'
NC='\033[0m'

# 按需调整每一步的等待时间
SLEEP_SHORT=3
SLEEP_LONG=5
SLEEP_CAMERA=8

# 1) LIMO 底盘驱动（旧工作区 agilex_ws）
echo -e "${GREEN}➤ 启动 LIMO 底盘驱动...${NC}"
gnome-terminal --tab --title="LIMO Base" -- bash -c "cd ~/agilex_ws && source devel/setup.bash && roslaunch limo_bringup limo_start.launch pub_odom_tf:=false; exec bash"
sleep ${SLEEP_LONG}

# 2) LIMO 导航（差速模型）
echo -e "${GREEN}➤ 启动 LIMO 导航（diff）...${NC}"
gnome-terminal --tab --title="LIMO Navigation" -- bash -c "cd ~/agilex_ws && source devel/setup.bash && roslaunch limo_bringup limo_navigation_diff.launch; exec bash"
sleep ${SLEEP_LONG}

# 3) 机械臂 MoveIt 仿真（旧工作区）
echo -e "${GREEN}➤ 启动机械臂 MoveIt 仿真...${NC}"
gnome-terminal --tab --title="Arm MoveIt" -- bash -c "cd ~/agilex_ws && source devel/setup.bash && roslaunch limo_cobot_moveit_config demo.launch; exec bash"
sleep ${SLEEP_LONG}

# 4) 机械臂同步节点（旧工作区）
echo -e "${GREEN}➤ 启动机械臂同步节点...${NC}"
gnome-terminal --tab --title="Arm Sync" -- bash -c "cd ~/agilex_ws && source devel/setup.bash && rosrun mycobot_280_moveit sync_plan.py _port:=/dev/ttyACM0 _baud:=115200; exec bash"
sleep ${SLEEP_LONG}

# 5) RealSense 相机
echo -e "${GREEN}➤ 启动 RealSense 相机...${NC}"
gnome-terminal --tab --title="RealSense" -- bash -c "cd ~/realsense_ws && source devel/setup.bash && roslaunch realsense2_camera rs_camera.launch; exec bash"
sleep ${SLEEP_CAMERA}

# 6) AprilTag/QR 检测（robot_vision_workspace）
echo -e "${GREEN}➤ 启动 AprilTag/QR 检测...${NC}"
gnome-terminal --tab --title="AprilTag Detector" -- bash -c "cd ~/robot_vision_workspace && source devel/setup.bash && rosrun my_apriltag apriltag_detector.py; exec bash"
sleep ${SLEEP_SHORT}

# 7) 多点导航（新工作区 limo_ws，运行拆分后的 limo_new 包）
echo -e "${GREEN}➤ 启动多点导航 (limo_new)...${NC}"
gnome-terminal --tab --title="MultiPoint Navigation" -- bash -c "cd ~/limo_ws && source devel/setup.bash && rosrun limo_new main.py; exec bash"

echo -e "${GREEN}✅ 所有节点已按顺序启动。${NC}"
echo -e "${GREEN}提示：保持各终端打开；关闭某终端会停止对应节点。${NC}"
