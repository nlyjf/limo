#!/usr/bin/env python3

import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
import yaml
import os

class HSVTuner:
    def __init__(self):
        # 获取参数
        camera_topic = rospy.get_param('~camera_topic', '/camera/color/image_raw')
        
        # 初始化 CvBridge
        self.bridge = CvBridge()
        
        # 订阅图像话题
        self.image_sub = rospy.Subscriber(camera_topic, Image, self.image_callback)
        
        # 存储最新图像
        self.latest_image = None
        
        # 创建 OpenCV 窗口和滑块
        cv2.namedWindow('HSV Tuner Controls')
        cv2.createTrackbar('H Min', 'HSV Tuner Controls', 0, 179, self.nothing)
        cv2.createTrackbar('H Max', 'HSV Tuner Controls', 179, 179, self.nothing)
        cv2.createTrackbar('S Min', 'HSV Tuner Controls', 0, 255, self.nothing)
        cv2.createTrackbar('S Max', 'HSV Tuner Controls', 255, 255, self.nothing)
        cv2.createTrackbar('V Min', 'HSV Tuner Controls', 0, 255, self.nothing)
        cv2.createTrackbar('V Max', 'HSV Tuner Controls', 255, 255, self.nothing)
        
        # 默认值（绿色范围）
        cv2.setTrackbarPos('H Min', 'HSV Tuner Controls', 49)
        cv2.setTrackbarPos('H Max', 'HSV Tuner Controls', 70)
        cv2.setTrackbarPos('S Min', 'HSV Tuner Controls', 48)
        cv2.setTrackbarPos('S Max', 'HSV Tuner Controls', 100)
        cv2.setTrackbarPos('V Min', 'HSV Tuner Controls', 50)
        cv2.setTrackbarPos('V Max', 'HSV Tuner Controls', 110)
        
        rospy.loginfo(f"Subscribed to {camera_topic}. Use GUI sliders to adjust HSV thresholds.")
        rospy.loginfo("Press 's' to save HSV params to hsv_params.yaml")
        rospy.loginfo("Press 'ESC' or close windows to quit.")
        
    def nothing(self, x):
        pass

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self.latest_image = cv_image
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: %s" % e)

    def run(self):
        rate = rospy.Rate(30)
        while not rospy.is_shutdown():
            if self.latest_image is not None:
                frame = self.latest_image.copy()
                
                # 获取滑块值
                h_min = cv2.getTrackbarPos('H Min', 'HSV Tuner Controls')
                h_max = cv2.getTrackbarPos('H Max', 'HSV Tuner Controls')
                s_min = cv2.getTrackbarPos('S Min', 'HSV Tuner Controls')
                s_max = cv2.getTrackbarPos('S Max', 'HSV Tuner Controls')
                v_min = cv2.getTrackbarPos('V Min', 'HSV Tuner Controls')
                v_max = cv2.getTrackbarPos('V Max', 'HSV Tuner Controls')
                
                # 转换为 HSV
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                
                # 创建掩码
                lower = np.array([h_min, s_min, v_min])
                upper = np.array([h_max, s_max, v_max])
                mask = cv2.inRange(hsv, lower, upper)
                
                # 可选：形态学操作（取消注释可启用）
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                # 在掩膜上进行 Canny 边缘检测
                # 注意：Canny 需要单通道灰度图，mask 已是二值图（0/255）
                edges = cv2.Canny(mask, threshold1=50, threshold2=150)
                
                # 创建叠加图像：在原图上用红色画边缘
                overlay = frame.copy()
                overlay[edges == 255] = [0, 0, 255]  # BGR: 红色
                
                # 显示多个窗口
                cv2.imshow('Original', frame)
                cv2.imshow('HSV', hsv)
                cv2.imshow('Mask', mask)
                cv2.imshow('Green Edge (Canny on Mask)', edges)
                cv2.imshow('Overlay (Red Edges)', overlay)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    # 保存 HSV 参数
                    params = {
                        'hsv_lower': [int(h_min), int(s_min), int(v_min)],
                        'hsv_upper': [int(h_max), int(s_max), int(v_max)]
                    }
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    yaml_path = os.path.join(script_dir, 'hsv_params.yaml')
                    with open(yaml_path, 'w') as f:
                        yaml.dump(params, f, default_flow_style=False)
                    rospy.loginfo(f"HSV parameters saved to {yaml_path}")
                    
                elif key == 27:  # ESC
                    rospy.signal_shutdown("User pressed ESC")
                    break
                    
            rate.sleep()
        
        cv2.destroyAllWindows()

if __name__ == '__main__':
    rospy.init_node('hsv_tuner', anonymous=True)
    tuner = HSVTuner()
    try:
        tuner.run()
    except rospy.ROSInterruptException:
        pass
    finally:
        cv2.destroyAllWindows()
