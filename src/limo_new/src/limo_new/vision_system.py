# 视觉与物体检测、视觉抓取
# -*- coding: utf-8 -*-
import rospy, cv2, numpy as np, threading, time
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from limo_new.chassis_alignment import ChassisAlignmentExplorer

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

        self.show_window = True
        self.window_name = "Vision Debug"
        self.roi_size = 50

        self.color_image = None
        self.color_image_lock = threading.Lock()
        rospy.Subscriber(self.color_topic, Image, self.color_image_callback)
        rospy.loginfo("视觉系统初始化完成, 镜头偏移: %dpx", self.camera_offset_pixels)

        self.chassis_aligner = ChassisAlignmentExplorer(
            frame_provider=self._get_color_frame,
            frame_lock=self.color_image_lock,
            lower_green=self.lower_green,
            upper_green=self.upper_green,
            area_threshold=self.area_threshold,
            pixel_to_meter=self.pixel_to_meter,
            show_window=self.show_window,
        )

    # 图像回调
    def color_image_callback(self, msg):
        try:
            with self.color_image_lock:
                self.color_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"图像转换错误: {e}")

    def _get_color_frame(self):
        return self.color_image

    # 夹爪安全控制
    def safe_gripper_control(self, value, speed, retry=30, verify=True, tolerance=1):
        """串口夹爪冗余发送，尽量避免丢包。"""
        if not self.mc:
            rospy.logwarn("夹爪未连接，跳过指令")
            return False

        last_read = None
        for i in range(retry):
            try:
                # 连续两次写指令，降低丢包概率
                self.mc.set_gripper_value(value, speed)
                time.sleep(0.12)
                self.mc.set_gripper_value(value, speed)
                time.sleep(0.18)

                if verify:
                    try:
                        last_read = self.mc.get_gripper_value()
                    except Exception:
                        last_read = None
                    if last_read is not None and abs(last_read - value) <= tolerance:
                        rospy.loginfo("夹爪指令确认成功(值:%d, 读回:%d)", value, last_read)
                        return True
            except Exception as e:
                rospy.logwarn(f"夹爪指令尝试{i+1}失败: {e}")

        if verify:
            rospy.logwarn("夹爪指令未确认，期望=%d, 最后读回=%s", value, last_read)
        else:
            rospy.loginfo(f"夹爪指令已发送(值:{value}, 重试:{retry}次)")
        return False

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

    def detect_blocks_sorted(self, color_image):
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blocks = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.area_threshold:
                continue
            m = cv2.moments(contour)
            if m["m00"] == 0:
                continue
            cx = int(m["m10"] / m["m00"])
            cy = int(m["m01"] / m["m00"])
            blocks.append({"center": (cx, cy), "area": area, "contour": contour})
        blocks.sort(key=lambda b: b["area"], reverse=True)
        return blocks

    def detect_target_in_roi(self, color_image, roi_center):
        if roi_center is None:
            return None
        h, w = color_image.shape[:2]
        half = self.roi_size // 2
        x1 = max(0, roi_center[0] - half)
        y1 = max(0, roi_center[1] - half)
        x2 = min(w, roi_center[0] + half)
        y2 = min(h, roi_center[1] + half)
        roi = color_image[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.area_threshold:
            return None
        m = cv2.moments(c)
        if m["m00"] == 0:
            return None
        cx = int(m["m10"] / m["m00"]) + x1
        cy = int(m["m01"] / m["m00"]) + y1
        return (cx, cy)

    def draw_debug(self, image, blocks=None, target=None, roi_center=None):
        if not self.show_window:
            return
        frame = image.copy()
        h, w = frame.shape[:2]
        center = (w // 2, h // 2 + self.camera_offset_pixels)
        cv2.circle(frame, center, 5, (0, 0, 255), -1)
        if blocks:
            colors = [(0, 0, 255), (0, 255, 255), (255, 0, 0)]
            labels = ["Large", "Medium", "Small"]
            for idx, blk in enumerate(blocks[:3]):
                cx, cy = blk["center"]
                color = colors[idx] if idx < len(colors) else (255, 255, 255)
                label = labels[idx] if idx < len(labels) else f"B{idx+1}"
                cv2.circle(frame, (cx, cy), 6, color, -1)
                cv2.putText(frame, label, (cx-15, cy-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if roi_center:
            half = self.roi_size // 2
            cv2.rectangle(frame, (roi_center[0]-half, roi_center[1]-half), (roi_center[0]+half, roi_center[1]+half), (0, 255, 0), 2)
            cv2.putText(frame, "ROI", (roi_center[0]-half, roi_center[1]-half-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if target:
            cv2.circle(frame, target, 8, (255, 0, 255), 2)
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

    # 视觉抓取流程
    def _pick_block_by_size(self, blocks, size_code):
        """按二维码 size_code 选择目标块: 30大/24中/15小；不足则回退最大。"""
        if not blocks:
            return None
        idx = 0
        if size_code == 24 and len(blocks) >= 2:
            idx = 1
        elif size_code == 15 and len(blocks) >= 3:
            idx = 2
        # 如果目标索引超出数量，自动回退到最大
        if idx >= len(blocks):
            idx = 0
        return blocks[idx]

    def execute_vision_grasping(self, path_id, size_code=None):
        rospy.loginfo(f"开始执行视觉抓取，路径ID: {path_id}")
        initial_pose = [0.220, 0.0, 0.220, -2.916, 0.0, -1.571]
        if not self.arm.move_to_pose_params(initial_pose):
            rospy.logerr("移动到校准位置失败")
            return False
        rospy.sleep(4)

        alignment_result = None
        try:
            target_type = "wrench" if path_id == 3 else ("nut" if path_id == 1 else "block")
            alignment_result = self.chassis_aligner.explore_and_align(wait_after_pose=2.0, target_type=target_type)
            rospy.loginfo(
                "底盘探索结果：底部满足=%s，横向三等分满足=%s，检测物体数=%d",
                alignment_result.get("bottom_ok"),
                alignment_result.get("thirds_ok"),
                len(alignment_result.get("objects", [])),
            )
        except Exception as e:
            rospy.logwarn(f"底盘探索异常: {e}")

        detect_func = None
        obj_name, grasp_z, close_val = "", 0.130, 10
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

        # 10 秒多物块检测并排序
        detection_deadline = time.time() + 10.0
        last_blocks = []
        target_center = None
        target_block = None
        while time.time() < detection_deadline:
            with self.color_image_lock:
                if self.color_image is None:
                    rospy.sleep(0.05)
                    continue
                img = self.color_image.copy()
            blocks = self.detect_blocks_sorted(img)
            if blocks:
                last_blocks = blocks
                chosen = self._pick_block_by_size(blocks, size_code)
                target_block = chosen
                target_center = chosen["center"] if chosen else None
            self.draw_debug(img, blocks=blocks, target=target_center)
            rospy.sleep(0.05)

        if not target_center:
            rospy.logwarn("未在10秒内检测到目标物块，跳过视觉校准直接抓取流程")
        else:
            chosen_size = {30: "大", 24: "中", 15: "小"}.get(size_code, "大")
            rospy.loginfo("检测到物块(大/中/小)数量: %d，选择%s物块", len(last_blocks), chosen_size)

        calibrated_pose = initial_pose[:]

        # 单次初次校准
        if target_center:
            with self.color_image_lock:
                latest_img = self.color_image.copy() if self.color_image is not None else None
            h, w = latest_img.shape[:2] if latest_img is not None else (0, 0)
            center_x = w // 2
            center_y = h // 2 + self.camera_offset_pixels
            cx, cy = target_center
            dx, dy = cx - center_x, cy - center_y

            dy_adjust = -dx * self.pixel_to_meter
            dx_adjust = 0 if path_id == 3 else -dy * self.pixel_to_meter
            calibrated_pose[0] += dx_adjust
            calibrated_pose[1] += dy_adjust
            rospy.loginfo("初次校准: dx=%d, dy=%d -> x=%.3f, y=%.3f", dx, dy, calibrated_pose[0], calibrated_pose[1])
            if not self.arm.move_to_pose_params(calibrated_pose):
                rospy.logwarn("初次校准移动失败，保持原位继续")
                calibrated_pose = initial_pose[:]
        else:
            rospy.loginfo("无目标中心，保持初始姿态进入后续流程")

        # 等待机械臂到位后再开启 ROI
        rospy.sleep(5)

        # ROI 固定在屏幕中下方校准点（不再跟随物块中心）
        roi_center = None
        with self.color_image_lock:
            img_after_first = self.color_image.copy() if self.color_image is not None else None
        if img_after_first is not None:
            h, w = img_after_first.shape[:2]
            roi_center = (w // 2, h // 2 + self.camera_offset_pixels)
        rospy.loginfo("ROI 中心(固定校准点): %s", roi_center)
        if img_after_first is not None:
            self.draw_debug(img_after_first, blocks=None, target=roi_center, roi_center=roi_center)

        # ROI 区域内限定次数校准，不再全局校准
        roi_attempts = 0
        max_roi_attempts = 3
        while roi_attempts < max_roi_attempts and roi_center is not None:
            with self.color_image_lock:
                if self.color_image is None:
                    rospy.sleep(0.1)
                    continue
                roi_frame = self.color_image.copy()
            roi_target = self.detect_target_in_roi(roi_frame, roi_center)
            self.draw_debug(roi_frame, target=roi_target, roi_center=roi_center)
            if roi_target is None:
                rospy.logwarn("ROI 内未检测到目标颜色，结束校准直接抓取")
                break

            dx_roi = roi_target[0] - roi_center[0]
            if abs(dx_roi) <= self.alignment_threshold:
                rospy.loginfo("ROI 校准完成，水平对齐")
                break

            dy_adjust = -dx_roi * self.pixel_to_meter
            calibrated_pose[1] += dy_adjust
            rospy.loginfo("ROI 校准 #%d: dx=%d -> y=%.3f", roi_attempts + 1, dx_roi, calibrated_pose[1])
            if not self.arm.move_to_pose_params(calibrated_pose):
                rospy.logwarn("ROI 校准移动失败，结束校准")
                break
            roi_attempts += 1
            rospy.sleep(2)

        # 抓取
        rospy.loginfo("张开夹爪...")
        self.safe_gripper_control(value=100, speed=50, retry=4)
        rospy.sleep(3)

        grasp_pose = calibrated_pose.copy()
        grasp_pose[2] = grasp_z
        if not self.arm.move_to_pose_params(grasp_pose):
            rospy.logerr("移动到抓取位置失败")
            return False
        rospy.sleep(3)

        rospy.loginfo(f"闭合夹爪抓取{obj_name}...")
        self.safe_gripper_control(value=close_val, speed=50, retry=10)
        rospy.sleep(3)

        lift_pose = calibrated_pose.copy()
        lift_pose[2] = 0.220
        if not self.arm.move_to_pose_params(lift_pose):
            rospy.logerr("抬起到安全高度失败")
            return False
        rospy.sleep(3)
        rospy.loginfo(f"{obj_name}抓取流程完成")
        return True
