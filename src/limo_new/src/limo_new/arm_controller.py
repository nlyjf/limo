 # 机械臂与夹爪控制（MoveIt）
 # -*- coding: utf-8 -*-
import rospy, sys, time
import moveit_commander
from geometry_msgs.msg import Pose
from tf.transformations import quaternion_from_euler

class ArmController:
    def __init__(self, group_name="arm_group"):
        rospy.loginfo("正在初始化机械臂...")
        moveit_commander.roscpp_initialize(sys.argv)
        self.move_group = moveit_commander.MoveGroupCommander(group_name)
        self.move_group.set_pose_reference_frame("base_link")
        self.move_group.set_max_velocity_scaling_factor(0.3)
        self.move_group.set_max_acceleration_scaling_factor(0.3)
        rospy.loginfo("机械臂连接成功")
        self.move_arm_to_initial_pose()

    # 基础姿态
    def move_arm_to_initial_pose(self):
        self._move_to_joint_positions([0, 0, 0, 0, 0, 0], desc="初始姿态")

    def move_arm_to_calibration_pose(self):
        joints = [0.0007949999999996571, -0.6330174310000003, 0.08371198799999968,
                  -0.5501004430000003, 0.0007949999999996571, 0.0007949999999996571]
        self._move_to_joint_positions(joints, desc="标定姿态")

    def move_arm_to_jiazhua_pose1(self):
        # 笛卡尔抓取位姿
        target_pose = Pose()
        target_pose.position.x = 0.220
        target_pose.position.y = 0.0
        target_pose.position.z = 0.220
        q = quaternion_from_euler(-2.916, 0.0, -1.571)
        target_pose.orientation.x, target_pose.orientation.y, target_pose.orientation.z, target_pose.orientation.w = q
        self._move_to_pose(target_pose, desc="抓取姿态（笛卡尔）")

    def move_arm_to_jiazhua_pose2(self):
        joints = [0.0007949999999996571, -1.4320356790000004, 0.0007949999999996571,
                  0.2765568009999999, 0.0007949999999996571, -0.0004613180000001549]
        self._move_to_joint_positions(joints, desc="投放姿态（关节）")

    # 基础执行
    def _move_to_joint_positions(self, joint_positions, desc=""):
        try:
            if desc: rospy.loginfo("移动机械臂到%s", desc)
            self.move_group.set_joint_value_target(joint_positions)
            success = self.move_group.go(wait=True)
            self.move_group.stop()
            self.move_group.clear_pose_targets()
            if success:
                rospy.loginfo("%s完成", desc)
            else:
                rospy.logwarn("%s失败", desc)
        except Exception as e:
            rospy.logerr("%s出错: %s", desc, e)

    def _move_to_pose(self, pose, desc=""):
        try:
            if desc: rospy.loginfo("移动机械臂到%s", desc)
            self.move_group.set_pose_target(pose)
            planning_result = self.move_group.plan()
            if isinstance(planning_result, tuple):
                success, plan = planning_result[0], planning_result[1]
            else:
                success, plan = planning_result, planning_result
            if success and plan:
                self.move_group.execute(plan, wait=True)
                self.move_group.stop()
                self.move_group.clear_pose_targets()
                rospy.loginfo("%s完成", desc)
                return True
            rospy.logwarn("%s规划失败", desc)
            return False
        except Exception as e:
            rospy.logerr("%s出错: %s", desc, e)
            return False

    def move_to_pose_params(self, pose_params):
        x, y, z, roll, pitch, yaw = pose_params
        target_pose = Pose()
        target_pose.position.x = x
        target_pose.position.y = y
        target_pose.position.z = z
        q = quaternion_from_euler(roll, pitch, yaw)
        target_pose.orientation.x, target_pose.orientation.y, target_pose.orientation.z, target_pose.orientation.w = q
        return self._move_to_pose(target_pose, desc="自定义位姿")

    # 夹爪控制通过 VisionSystem.safe_gripper_control 调用（串口在 VisionSystem 内部）
