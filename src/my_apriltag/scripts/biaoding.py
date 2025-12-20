#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError

class GreenObjectDetector:
    def __init__(self):
        # 获取 ROS 参数
        camera_topic = rospy.get_param('~camera_topic', '/camera/color/image_raw')
        self.area_threshold = rospy.get_param('~area_threshold', 100)  # 默认100像素

        # 初始化 CvBridge
        self.bridge = CvBridge()
        
        # 订阅图像话题
        self.image_sub = rospy.Subscriber(camera_topic, Image, self.image_callback)
        
        rospy.loginfo(f"Subscribing to camera topic: {camera_topic}")
        rospy.loginfo(f"Using area threshold: {self.area_threshold} pixels to filter small contours")
        rospy.loginfo("Press 'q' in any OpenCV window to quit.")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except CvBridgeError as e:
            rospy.logerr(f"CvBridge Error: {e}")
            return

        # 转换到 HSV 色彩空间
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # 使用你标定的绿色 HSV 范围
        lower_green = np.array([30, 46, 64])
        upper_green = np.array([80, 105, 98])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # 形态学去噪：先开运算（去噪点），再闭运算（填充孔洞）
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # =============================
        # ✅ 核心：用掩膜找封闭轮廓（代表连续物体）
        # =============================
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 过滤面积小于阈值的轮廓（去除噪声）
        valid_contours = [c for c in contours if cv2.contourArea(c) >= self.area_threshold]

        # 按面积从小到大排序
        valid_contours.sort(key=cv2.contourArea)

        # 只取前3个目标
        top3_contours = valid_contours[:3]

        # 创建标注图像
        labeled_img = cv_image.copy()

        # 绘制轮廓并标注序号（1 = 面积最小，2 = 中，3 = 最大）
        for idx, cnt in enumerate(top3_contours):
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

            # 绘制蓝色轮廓
            cv2.drawContours(labeled_img, [cnt], -1, (255, 0, 0), 2)

            # 标注序号（黄色）
            cv2.putText(
                labeled_img,
                str(idx + 1),
                (cx - 10, cy + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),  # BGR: Yellow
                2,
                cv2.LINE_AA
            )

        # =============================
        # 🔍 可选：Canny 边缘可视化（仅用于显示，不用于检测！）
        # =============================
        edges = cv2.Canny(mask, 50, 150)
        overlay_edges = cv_image.copy()
        overlay_edges[edges == 255] = [0, 0, 255]  # 红色边缘

        # =============================
        # 显示所有窗口
        # =============================
        cv2.imshow("Original", cv_image)
        cv2.imshow("Green Mask", mask)
        cv2.imshow("Canny Edge on Green", edges)
        cv2.imshow("Overlay Red Edges", overlay_edges)
        cv2.imshow("Labeled Green Objects (1=smallest)", labeled_img)

        # 检测 'q' 键退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            rospy.signal_shutdown("User pressed 'q' to quit.")

    def shutdown_hook(self):
        cv2.destroyAllWindows()
        rospy.loginfo("OpenCV windows closed.")


if __name__ == '__main__':
    rospy.init_node('green_object_detector', anonymous=True, log_level=rospy.INFO)
    detector = GreenObjectDetector()
    rospy.on_shutdown(detector.shutdown_hook)
    
    try:
        rospy.spin()
    except KeyboardInterrupt:
        rospy.loginfo("Shutting down due to KeyboardInterrupt.")
    finally:
        cv2.destroyAllWindows()
