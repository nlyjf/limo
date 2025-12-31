# -*- coding: utf-8 -*-
import time
import cv2
import numpy as np
import rospy
from geometry_msgs.msg import Twist


class ChassisAlignmentExplorer:
    """在尺寸判定前，通过相机引导底盘做小幅探索与对齐。"""

    def __init__(
        self,
        frame_provider,
        frame_lock,
        lower_green=None,
        upper_green=None,
        area_threshold=100,
        pixel_to_meter=0.032 / 140.0,
        show_window=True,
    ):
        self.frame_provider = frame_provider
        self.frame_lock = frame_lock
        self.lower_green = np.array(lower_green if lower_green is not None else [37, 57, 62], dtype=np.uint8)
        self.upper_green = np.array(upper_green if upper_green is not None else [85, 125, 125], dtype=np.uint8)
        self.area_threshold = area_threshold
        self.pixel_to_meter = pixel_to_meter
        self.show_window = show_window
        self.window_name = "Chassis Explorer"
        self.cmd_vel_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

    def _get_frame(self):
        if self.frame_provider is None:
            return None
        with self.frame_lock:
            frame = self.frame_provider()
            if frame is None:
                return None
            return frame.copy()

    def _wait_for_frame(self, timeout=3.0):
        deadline = time.time() + timeout
        while time.time() < deadline and not rospy.is_shutdown():
            frame = self._get_frame()
            if frame is not None:
                return frame
            rospy.sleep(0.05)
        return None

    def _detect_objects(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_green, self.upper_green)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.area_threshold:
                continue
            x, y, w, h = cv2.boundingRect(c)
            cx = x + w // 2
            cy = y + h // 2
            objects.append({"center": (cx, cy), "area": area, "bbox": (x, y, w, h)})
        objects.sort(key=lambda o: o["area"], reverse=True)
        return objects

    def _draw_guides(self, frame, objects):
        if not self.show_window:
            return
        h, w = frame.shape[:2]
        bottom_line = int(h * 0.75)
        third = w // 3
        cv2.line(frame, (third, 0), (third, h), (0, 255, 255), 1)
        cv2.line(frame, (third * 2, 0), (third * 2, h), (0, 255, 255), 1)
        cv2.line(frame, (0, bottom_line), (w, bottom_line), (0, 255, 0), 1)
        cv2.rectangle(frame, (0, bottom_line), (w, h), (0, 200, 0), 1)
        for idx, obj in enumerate(objects[:3]):
            cx, cy = obj["center"]
            x, y, bw, bh = obj["bbox"]
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 0), 1)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"#{idx+1}", (cx - 10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imshow(self.window_name, frame)
        cv2.waitKey(1)

    def _has_bottom_object(self, objects, img_h, target_type):
        """根据目标类型判断是否有物体处于底部四分之一区域。"""
        if not objects:
            return False
        bottom_start = int(img_h * 0.75)
        for obj in objects:
            if target_type == "wrench":
                _, y, _, h = obj["bbox"]
                if y >= bottom_start and y + h <= img_h:
                    return True
            else:
                _, cy = obj["center"]
                if cy >= bottom_start:
                    return True
        return False

    def _center_in_third(self, x_coord, third_index, img_w):
        third_w = img_w / 3.0
        return (third_index * third_w) <= x_coord < ((third_index + 1) * third_w)

    def _publish_delta(self, dx_m, dy_m, speed=0.01):  # 探索速度
        dx_m = float(dx_m)
        dy_m = float(dy_m)
        if abs(dx_m) < 1e-4 and abs(dy_m) < 1e-4:
            return
        duration = max(abs(dx_m), abs(dy_m)) / max(speed, 1e-4)
        twist = Twist()
        twist.linear.x = speed * np.sign(dx_m) if abs(dx_m) > 1e-4 else 0.0
        twist.linear.y = speed * np.sign(dy_m) if abs(dy_m) > 1e-4 else 0.0
        rate = rospy.Rate(15)
        start = time.time()
        while time.time() - start < duration and not rospy.is_shutdown():
            self.cmd_vel_pub.publish(twist)
            rate.sleep()
        self.cmd_vel_pub.publish(Twist())

    def _lateral_bottom_search(self, step=0.01, target_type="block", timeout=15.0):
        moved = 0.0
        last_objects = []
        start = time.time()
        # 持续微移直到检测到物体进入底部四分之一，超时则返回失败
        while time.time() - start < timeout and not rospy.is_shutdown():
            frame = self._get_frame()
            if frame is None:
                rospy.sleep(0.05)
                continue
            objects = self._detect_objects(frame)
            last_objects = objects
            self._draw_guides(frame, objects)

            img_h = frame.shape[0] if frame is not None else 0
            if not objects:
                rospy.loginfo("未检测到物体，继续向右微移")
                self._publish_delta(0.0, -step)  # 右移需使用负向 y
                moved -= step
                rospy.sleep(0.4)
                continue

            if self._has_bottom_object(objects, img_h, target_type):
                rospy.loginfo("底部四分之一区域检测到物体形心")
                return True, objects

            rospy.loginfo("物体高于底部区域，继续向左微移")
            self._publish_delta(0.0, step)
            moved += step
            rospy.sleep(0.4)

        rospy.logwarn("Bottom quarter search ended without success")
        return False, last_objects

    def _vertical_three_alignment(self, step=0.01, timeout=15.0):
        moved = 0.0
        last_objects = []
        start = time.time()
        # 持续调整上下位移直到三等分区域均有物体且处于底部四分之一，超时则返回部分结果
        while time.time() - start < timeout and not rospy.is_shutdown():
            frame = self._get_frame()
            if frame is None:
                rospy.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            objects = self._detect_objects(frame)
            objects = sorted(objects, key=lambda o: o["center"][0])
            last_objects = objects
            bottom_line = int(h * 0.75)
            target_y = int(h * 0.875)

            left_has = any(self._center_in_third(o["center"][0], 0, w) for o in objects)
            right_has = any(self._center_in_third(o["center"][0], 2, w) for o in objects)

            if not left_has:
                rospy.loginfo("左侧无物体，持续向下微移")
                self._publish_delta(step, 0.0)
                moved += step
                rospy.sleep(0.4)
                continue
            if not right_has:
                rospy.loginfo("右侧无物体，持续向上微移")
                self._publish_delta(-step, 0.0)
                moved -= step
                rospy.sleep(0.4)
                continue

            thirds_ok = len(objects) >= 3 and all(self._center_in_third(objects[i]["center"][0], i, w) for i in range(3))
            bottom_ok = len(objects) >= 3 and all(objects[i]["center"][1] >= bottom_line for i in range(3))
            self._draw_guides(frame, objects)
            if thirds_ok and bottom_ok:
                rospy.loginfo("底部四分之一内三物体已分布在三等分区域")
                return True, objects

            if not objects:
                rospy.sleep(0.2)
                continue

            avg_y = np.mean([o["center"][1] for o in objects[:3]]) if objects else h * 0.8
            dy_px = target_y - avg_y
            dx_m = float(np.clip(dy_px * self.pixel_to_meter, -0.05, 0.05))
            if abs(dx_m) < 0.002:
                rospy.sleep(0.2)
                continue
            self._publish_delta(dx_m, 0.0)
            moved += dx_m
            rospy.sleep(0.4)

        rospy.logwarn("Vertical alignment finished with partial result")
        return False, last_objects

    def explore_and_align(self, wait_after_pose=2.0, target_type="block"):
        if wait_after_pose > 0:
            rospy.sleep(wait_after_pose)
        first_frame = self._wait_for_frame(timeout=3.0)
        if first_frame is None:
            rospy.logwarn("未获取到相机画面，无法进行底盘对齐")
            return {"bottom_ok": False, "thirds_ok": False, "objects": []}
        bottom_ok, objs_after_bottom = self._lateral_bottom_search(target_type=target_type)
        thirds_ok, objs_after_vertical = self._vertical_three_alignment()
        final_objects = objs_after_vertical or objs_after_bottom or []
        return {"bottom_ok": bottom_ok, "thirds_ok": thirds_ok, "objects": final_objects}
