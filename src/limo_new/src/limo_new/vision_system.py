# 视觉与物体检测、视觉抓取
# -*- coding: utf-8 -*-
import rospy, cv2, numpy as np, threading, time
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image

class VisionSystem:
    def __init__(self, gripper, arm_controller):
        """
        gripper: 夹爪对象，需有 set_gripper_value
        arm_controller: ArmController 实例，用于 move_to_pose_params
        """
        self.mc = gripper  # 可能为 None
        self.arm = arm_controller

        self.bridge = CvBridge()
        self.color_topic = "/camera/color/image_raw"
        self.lower_green = np.array([37, 57, 62])
        self.upper_green = np.array([85, 125, 125])
        self.area_threshold = 100
        self.alignment_threshold = 20
        self.pixel_to_meter = 0.032 / 140.0
        self.camera_offset_mm = 54
        self.camera_offset_pixels = int(self.camera_offset_mm / (self.pixel_to_meter * 1000))

        self.color_image = None
        self.color_image_lock = threading.Lock()
        rospy.Subscriber(self.color_topic, Image, self.color_image_callback)
        rospy.loginfo("视觉系统初始化完成, 镜头偏移: %dpx", self.camera_offset_pixels)

    # 图像回调
    def color_image_callback(self, msg):
        try:
            with self.color_image_lock:
                self.color_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"图像转换错误: {e}")

    # 夹爪安全控制
    def safe_gripper_control(self, value, speed, retry=3):
        if self.mc:
            for i in range(retry):
                try:
                    self.mc.set_gripper_value(value, speed)
                    time.sleep(0.1)
                except Exception as e:
                    rospy.logwarn(f"夹爪指令尝试{i+1}失败: {e}")
            rospy.loginfo(f"夹爪指令已发送(值:{value}, 重试:{retry}次)")
        else:
            rospy.logwarn("夹爪未连接，跳过指令")

    # 物体检测
    def detect_nut(self, color_image):
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
        mask_dilated = cv2.dilate(mask, np.ones((15,15), np.uint8), iterations=2)
        mask_closed = cv2.morphologyEx(mask_dilated, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.area_threshold: return None
        M = cv2.moments(c)
        if M["m00"] == 0: return None
        return (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))

    def detect_block(self, color_image):
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.area_threshold: return None
        M = cv2.moments(c)
        if M["m00"] == 0: return None
        return (int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"]))

    def detect_wrench(self, color_image):
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return None, None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.area_threshold: return None, None
        rect = cv2.minAreaRect(c)
        y_coords = c[:,0,1]
        y_mid = (np.min(y_coords) + np.max(y_coords)) // 2
        line_mask = np.zeros(mask.shape[:2], dtype=np.uint8)
        cv2.line(line_mask, (0, y_mid), (mask.shape[1], y_mid), 255, 1)
        intersection = cv2.bitwise_and(mask, mask, mask=line_mask)
        non_zero = np.where(intersection > 0)[1]
        if len(non_zero)==0:
            cx, cy = int(rect[0][0]), int(rect[0][1])
            return (cx, cy), rect
        cx = (np.min(non_zero)+np.max(non_zero))//2
        cy = y_mid
        return (cx, cy), rect

    # 视觉抓取流程
    def execute_vision_grasping(self, path_id):
        rospy.loginfo(f"开始执行视觉抓取，路径ID: {path_id}")
        initial_pose = [0.230, 0.0, 0.220, -2.916, 0.0, -1.571]
        if not self.arm.move_to_pose_params(initial_pose):
            rospy.logerr("移动到校准位置失败")
            return False
        rospy.sleep(4)

        if path_id == 1:
            detect_func = self.detect_nut
            obj_name, grasp_z, close_val = "螺母", 0.132, 10
        elif path_id == 2:
            detect_func = self.detect_block
            obj_name, grasp_z, close_val = "方块", 0.130, 10
        elif path_id == 3:
            detect_func = self.detect_wrench
            obj_name, grasp_z, close_val = "扳手", 0.130, 5
        else:
            rospy.logwarn("未知路径ID: %s", path_id)
            return False

        calib_count = 0
        max_calib = 5
        while calib_count < max_calib:
            with self.color_image_lock:
                if self.color_image is None:
                    rospy.logwarn("图像为空，等待...")
                    rospy.sleep(0.1)
                    continue
                img = self.color_image.copy()
            if path_id == 3:
                block_pos, _ = detect_func(img)
            else:
                block_pos = detect_func(img)
            if block_pos is None:
                rospy.logwarn(f"未检测到{obj_name}，继续校准...")
                calib_count += 1
                rospy.sleep(0.5)
                continue

            h, w = img.shape[:2]
            center_x = w // 2
            center_y = h // 2 + self.camera_offset_pixels
            cx, cy = block_pos
            dx, dy = cx - center_x, cy - center_y

            alignment_ok = (abs(dx) <= self.alignment_threshold) and \
                           (abs(dy) <= self.alignment_threshold or path_id == 3)
            if alignment_ok:
                rospy.loginfo(f"视觉校准完成，{obj_name}已对齐")
                break

            dy_adjust = -dx * self.pixel_to_meter
            dx_adjust = 0 if path_id == 3 else -dy * self.pixel_to_meter
            initial_pose[0] += dx_adjust
            initial_pose[1] += dy_adjust
            rospy.loginfo(f"校准调整#{calib_count+1}: dx={dx}px, dy={dy}px -> x={initial_pose[0]:.3f}, y={initial_pose[1]:.3f}")
            if not self.arm.move_to_pose_params(initial_pose):
                rospy.logerr("校准移动失败")
                return False
            rospy.sleep(2)
            calib_count += 1

        # 抓取
        rospy.loginfo("张开夹爪...")
        self.safe_gripper_control(value=100, speed=50, retry=4)
        rospy.sleep(3)

        grasp_pose = initial_pose.copy()
        grasp_pose[2] = grasp_z
        if not self.arm.move_to_pose_params(grasp_pose):
            rospy.logerr("移动到抓取位置失败")
            return False
        rospy.sleep(3)

        rospy.loginfo(f"闭合夹爪抓取{obj_name}...")
        self.safe_gripper_control(value=close_val, speed=50, retry=4)
        rospy.sleep(3)

        lift_pose = initial_pose.copy()
        lift_pose[2] = 0.220
        if not self.arm.move_to_pose_params(lift_pose):
            rospy.logerr("抬起到安全高度失败")
            return False
        rospy.sleep(3)
        rospy.loginfo(f"{obj_name}抓取流程完成")
        return True
