# 主控制类：任务队列、导航、标定、回调
# -*- coding: utf-8 -*-
import rospy, actionlib, math, threading, time
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from geometry_msgs.msg import Quaternion, Twist
from std_msgs.msg import String, Int32
from tf.transformations import quaternion_from_euler
from pymycobot.mycobot import MyCobot
import tf

from limo_new.path_config import PATHS, GOAL_TIMEOUT, GOAL_TOLERANCE, MID_POSE, HOME_POSE
from limo_new.arm_controller import ArmController
from limo_new.vision_system import VisionSystem

class MultiPointNavigation:
    def __init__(self):
        rospy.init_node('multipoint_navigation', anonymous=False)

        # 机械臂 & 夹爪
        self.mc = self._init_gripper()
        self.arm = ArmController()
        self.vision = VisionSystem(self.mc, self.arm)
        # 初始化张开状态使用安全控制，避免串口丢包
        self.vision.safe_gripper_control(value=100, speed=50, retry=3)

        # move_base 相关配置
        self.client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        rospy.loginfo("等待move_base action服务器启动...")
        self.client.wait_for_server()
        rospy.loginfo("move_base action服务器已连接")

        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.goal_tolerance = rospy.get_param('~goal_tolerance', GOAL_TOLERANCE)
        self.goal_timeout = rospy.get_param('~goal_timeout', GOAL_TIMEOUT)
        self.mid_pose = tuple(rospy.get_param('~mid_pose', list(MID_POSE)))
        self.home_pose = tuple(rospy.get_param('~home_pose', list(HOME_POSE)))

        rospy.Subscriber("/multipoint_navigation/task", String, self.task_callback)
        rospy.Subscriber("/calibration/relative_position", String, self.relative_position_callback)
        rospy.Subscriber("/multipoint_navigation/test_command", String, self.test_command_callback)

        self.feedback_pub = rospy.Publisher("/multipoint_navigation/feedback", String, queue_size=10)
        self.status_pub = rospy.Publisher("/multipoint_navigation/status", Int32, queue_size=10)
        self.calibration_pub = rospy.Publisher("/calibration/request", String, queue_size=10)

        self.current_status = 0
        self.pending_tasks = []
        self.current_task_index = -1

        self.paths = PATHS
        self.relative_positions = {}
        self.calibration_in_progress = False
        self.current_calibration_target = None
        self.current_size_code = None
        self.drop_count = 0
        self.completed_paths = 0
        self.final_nav_done = False

        rospy.loginfo("多点导航节点初始化完成，等待任务指令...")
        self.publish_status(0)
        self.task_check_timer = rospy.Timer(rospy.Duration(1.0), self.check_pending_tasks)

    # --- 初始化夹爪 ---
    def _init_gripper(self):
        try:
            mc = MyCobot("/dev/ttyACM0", 115200)
            rospy.loginfo("夹爪串口连接成功")
            time.sleep(0.1)
            return mc
        except Exception as e:
            rospy.logerr(f"夹爪连接失败: {e}")
            return None

    # --- 任务回调与队列 ---
    def test_command_callback(self, msg):
        rospy.loginfo("收到测试命令: %s", msg.data)
        self.task_callback(msg)

    def task_callback(self, msg):
        try:
            task_data = msg.data
            rospy.loginfo("接收到任务指令: %s", task_data)
            if ':' not in task_data:
                rospy.logwarn("任务格式错误，缺少冒号: %s", task_data)
                return
            path_id_str, value_str = task_data.split(':')
            path_id = int(path_id_str.strip())
            value = int(value_str.strip())
            if path_id not in self.paths:
                rospy.logwarn("无效的路径ID: %d", path_id)
                return
            for task in self.pending_tasks:
                if task['path_id'] == path_id:
                    rospy.loginfo("任务已存在，忽略重复的路径ID: %d", path_id)
                    return
            task = {'path_id': path_id, 'value': value, 'waypoints': self.paths[path_id], 'status': 'pending'}
            self.pending_tasks.append(task)
            self.publish_feedback("任务已添加: 路径%d", path_id)
            self.pending_tasks.sort(key=lambda x: x['path_id'])
            if self.current_status == 0:
                self.check_pending_tasks(None)
        except Exception as e:
            rospy.logerr("处理任务指令时出错: %s", e)
            import traceback; rospy.logerr(traceback.format_exc())

    def check_pending_tasks(self, event=None):
        if self.current_status == 1:
            return
        if not self.pending_tasks:
            rospy.loginfo("当前无待处理任务")
            if self.completed_paths >= 3 and not self.final_nav_done:
                self.publish_status(1)
                self.navigate_to_mid_and_home()
                self.publish_status(0)
                self.final_nav_done = True
            return
        next_task = None
        for i, t in enumerate(self.pending_tasks):
            if t['status'] == 'pending':
                next_task = t
                self.current_task_index = i
                break
        if next_task:
            self.execute_task(next_task)
        else:
            self.pending_tasks = [t for t in self.pending_tasks if t['status'] == 'pending']
            rospy.loginfo("所有任务已完成")
            if self.completed_paths >= 3 and not self.final_nav_done:
                self.publish_status(1)
                self.navigate_to_mid_and_home()
                self.publish_status(0)
                self.final_nav_done = True
            self.publish_status(0)

    def execute_task(self, task):
        """执行单个任务并在完成后推进队列。"""
        try:
            path_id = task.get('path_id')
            self.current_size_code = task.get('value')
            task['status'] = 'in_progress'
            self.publish_status(1)
            rospy.loginfo("开始执行任务: 路径%d, 值=%s", path_id, str(task.get('value')))

            waypoints = task.get('waypoints', [])
            success = self.execute_path(path_id, waypoints)

            if success:
                task['status'] = 'completed'
                rospy.loginfo("任务完成: 路径%d", path_id)
                self.completed_paths += 1
                self.publish_status(0)
            else:
                task['status'] = 'failed'
                rospy.logwarn("任务失败: 路径%d", path_id)
                self.publish_status(-1)

            self.current_status = 0
            self.current_task_index = -1
        except Exception as e:
            rospy.logerr("执行任务异常: %s", e)
            task['status'] = 'failed'
            self.current_status = 0
            self.current_task_index = -1
            self.publish_status(-1)

        rospy.sleep(1.0)
        self.check_pending_tasks(None)

    # --- 发布 ---
    def publish_feedback(self, message, *args):
        try:
            formatted = message % args if args else message
            msg = String(); msg.data = formatted
            self.feedback_pub.publish(msg)
            rospy.loginfo("反馈消息: %s", formatted)
        except Exception as e:
            rospy.logerr("发布反馈消息出错: %s", e)

    def publish_status(self, status):
        try:
            self.current_status = status
            msg = Int32(); msg.data = status
            self.status_pub.publish(msg)
            rospy.loginfo("发布状态: %d", status)
        except Exception as e:
            rospy.logerr("发布状态消息时出错: %s", e)

    def publish_calibration_request(self, request):
        try:
            msg = String(); msg.data = request
            self.calibration_pub.publish(msg)
            rospy.loginfo("发布标定请求: %s", request)
        except Exception as e:
            rospy.logerr("发布标定请求时出错: %s", e)

    # --- 导航 ---
    def create_goal(self, x, y, yaw_degrees):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        yaw_radians = math.radians(yaw_degrees)
        q = quaternion_from_euler(0, 0, yaw_radians)
        goal.target_pose.pose.orientation = Quaternion(*q)
        return goal

    def send_goal(self, goal, goal_index, total_goals, waypoint_index=None, path_id=None):
        rospy.loginfo("发送目标点 %d/%d: x=%.2f, y=%.2f (超时: %.1f秒)",
                      goal_index, total_goals,
                      goal.target_pose.pose.position.x,
                      goal.target_pose.pose.position.y,
                      self.goal_timeout)
        self.client.send_goal(goal)
        finished = self.client.wait_for_result(rospy.Duration(self.goal_timeout))
        if not finished:
            rospy.logwarn("目标点 %d 超时，取消当前目标", goal_index)
            self.client.cancel_goal()
            return False
        state = self.client.get_state()
        if state == actionlib.GoalStatus.SUCCEEDED:
            rospy.loginfo("成功到达目标点 %d/%d", goal_index, total_goals)
            if waypoint_index is not None and path_id is not None:
                self.adjust_arm_pose_based_on_location(waypoint_index, path_id)
            return True
        rospy.logwarn("未能到达目标点 %d/%d，状态: %d", goal_index, total_goals, state)
        return False

    def execute_path(self, path_id, waypoints):
        rospy.loginfo("开始执行路径%d，共%d个目标点", path_id, len(waypoints))
        for i, (x, y, yaw) in enumerate(waypoints, start=1):
            if rospy.is_shutdown():
                rospy.loginfo("节点关闭，停止导航")
                return False
            goal = self.create_goal(x, y, yaw)
            if not self.send_goal(goal, i, len(waypoints), waypoint_index=i, path_id=path_id):
                self.publish_feedback("路径%d执行失败，目标点%d未到达", path_id, i)
                return False
            rospy.sleep(5.0)
        rospy.loginfo("路径%d执行完成！", path_id)
        self.publish_feedback("路径%d执行完成", path_id)
        return True

    # --- 位姿/抓取调整 ---
    def adjust_arm_pose_based_on_location(self, waypoint_index, path_id):
        if waypoint_index == 1:  # 抓取点
            rospy.loginfo("到达抓取点，执行标定与抓取流程")
            success = self.execute_calibration_and_grasp(path_id, self.current_size_code)
            self.publish_feedback(f"路径{path_id}标定和抓取{'成功' if success else '失败'}")
        elif waypoint_index == 4:  # 投放点
            rospy.loginfo("到达放置位置，调整为投放姿态")
            # 确保底盘保持静止
            try:
                self.client.cancel_all_goals()
                self.cmd_vel_pub.publish(Twist())
            except Exception:
                pass
            self.arm.move_arm_to_jiazhua_pose2()
            rospy.sleep(2)
            rospy.loginfo("投放物品...")
            self.vision.safe_gripper_control(value=100, speed=50, retry=10)
            rospy.sleep(3)
            rospy.loginfo("返回机械臂到初始位置")
            self.arm.move_arm_to_initial_pose()
            rospy.sleep(5)  # 等待机械臂完全直立后再允许底盘继续
            self.publish_feedback("投放完成，机械臂已返回初始位置")
            self.drop_count += 1
            if self.drop_count >= 3:
                rospy.loginfo("已完成%d次投放", self.drop_count)

    # --- 标定与相对移动 ---
    def relative_position_callback(self, msg):
        if self.calibration_in_progress and self.current_calibration_target:
            try:
                dx, dy = map(float, msg.data.split(','))
                self.relative_positions[self.current_calibration_target] = (dx, dy)
                rospy.loginfo(f"收到目标{self.current_calibration_target}的相对位姿: dx={dx}, dy={dy}")
            except Exception as e:
                rospy.logerr(f"处理相对位姿时出错: {e}")

    def perform_relative_movement(self, dx_pixels, dy_pixels):
        try:
            rospy.loginfo(f"执行相对移动: dx={dx_pixels}, dy={dy_pixels}")
            scale = 0.001
            dx_m = dx_pixels * scale
            dy_m = dy_pixels * scale
            twist = Twist()
            twist.linear.x = max(min(-dy_m * 2, 0.1), -0.1)
            twist.linear.y = max(min(-dx_m * 2, 0.1), -0.1)
            if abs(dx_m) < 0.01 and abs(dy_m) < 0.01:
                rospy.loginfo("偏移量极小，跳过移动")
                return True
            duration = 2.0
            rate = rospy.Rate(10)
            start = rospy.Time.now().to_sec()
            while rospy.Time.now().to_sec() - start < duration:
                self.cmd_vel_pub.publish(twist)
                rate.sleep()
            twist.linear.x = twist.linear.y = 0.0
            self.cmd_vel_pub.publish(twist)
            rospy.loginfo("相对移动完成: dx=%.3fm, dy=%.3fm", dx_m, dy_m)
            return True
        except Exception as e:
            rospy.logerr(f"相对移动过程中出错: {e}")
            twist = Twist()
            self.cmd_vel_pub.publish(twist)
            return False

    def execute_calibration(self, target_id):
        try:
            rospy.loginfo(f"开始执行目标 {target_id} 的标定")
            self.publish_calibration_request(f"CALIBRATE:{target_id}")
            self.calibration_in_progress = True
            self.current_calibration_target = target_id
            rospy.sleep(3.0)
            if target_id in self.relative_positions:
                dx, dy = self.relative_positions[target_id]
                rospy.loginfo(f"对齐目标 {target_id}: dx={dx}, dy={dy}")
                success = self.perform_relative_movement(dx, dy)
                self.publish_feedback("CALIBRATION_%s", "COMPLETED" if success else "FAILED")
            else:
                rospy.logwarn(f"未收到目标 {target_id} 的相对位姿数据")
                self.publish_feedback("CALIBRATION_FAILED", f"No data for target {target_id}")
            self.publish_calibration_request("STOP_CALIBRATE")
            self.calibration_in_progress = False
            self.current_calibration_target = None
            return target_id in self.relative_positions
        except Exception as e:
            rospy.logerr(f"标定过程中出错: {e}")
            self.calibration_in_progress = False
            self.current_calibration_target = None
            self.publish_calibration_request("STOP_CALIBATE")
            return False

    def execute_calibration_and_grasp(self, path_id, size_code=None):
        try:
            rospy.loginfo(f"开始执行路径{path_id}的标定与抓取")
            self.arm.move_arm_to_jiazhua_pose1()
            rospy.sleep(2)
            calib_success = self.execute_calibration(path_id)
            if not calib_success:
                rospy.logwarn(f"路径{path_id}标定失败，继续尝试抓取")
            # 张开夹爪并抓取
            self.vision.safe_gripper_control(value=100, speed=50, retry=20)
            rospy.sleep(2)
            self.arm.move_arm_to_jiazhua_pose1()
            rospy.sleep(2)
            grasp_success = self.vision.execute_vision_grasping(path_id, size_code=size_code)
            self.arm.move_arm_to_initial_pose()
            rospy.sleep(2)
            return bool(grasp_success)
        except Exception as e:
            rospy.logerr(f"执行标定和抓取时出错: {e}")
            try: self.arm.move_arm_to_initial_pose()
            except: pass
            return False

    def navigate_to_mid_and_home(self):
        """任务全部完成后，先到中间点再回到起点。"""
        waypoints = [
            self.mid_pose,
            self.home_pose,
        ]
        rospy.loginfo("全部任务完成，开始返航：先到中间点再回起点")
        self.publish_feedback("任务完成，返航：中间点->起点")
        for idx, (x, y, yaw) in enumerate(waypoints, start=1):
            goal = self.create_goal(x, y, yaw)
            if not self.send_goal(goal, idx, len(waypoints)):
                rospy.logwarn("返航阶段第%d个目标未到达，停止返航", idx)
                return False
            rospy.sleep(3.0)
        rospy.loginfo("返航完成，已回到起点")
        self.publish_feedback("返航完成，已回到起点")
        return True

    def run(self):
        rospy.spin()
