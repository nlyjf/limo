#!/usr/bin/env python3
import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32MultiArray

class ROS2OPENCV:
    """简化版的ROS2OPENCV基类"""
    def __init__(self, node_name):
        rospy.init_node(node_name, anonymous=True)
        self.bridge = CvBridge()
        
        # 从参数服务器获取话题名称
        camera_topic = rospy.get_param('~camera_topic', '/camera/color/image_raw')
        self.output_topic = rospy.get_param('~output_topic', '/output_image')
        
        # 订阅图像
        rospy.Subscriber(camera_topic, Image, self.image_callback, queue_size=1, buff_size=2**24)
        
        # 发布处理后的图像
        self.image_pub = rospy.Publisher(self.output_topic, Image, queue_size=10)
        
        # 性能计数器
        self.frame_count = 0
        self.last_time = rospy.Time.now().to_sec()
        
        rospy.loginfo(f"初始化完成，订阅: {camera_topic}，发布: {self.output_topic}")
    
    def image_callback(self, msg):
        """处理图像回调"""
        try:
            self.frame_count += 1
            
            # 转换为OpenCV格式
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 处理图像
            processed_frame = self.process_image(frame)
            
            # 转换为ROS消息并发布
            if processed_frame is not None:
                image_msg = self.bridge.cv2_to_imgmsg(processed_frame, "bgr8")
                self.image_pub.publish(image_msg)
            
            # 计算FPS
            current_time = rospy.Time.now().to_sec()
            if current_time - self.last_time > 2.0:
                fps = self.frame_count / (current_time - self.last_time)
                rospy.loginfo(f"处理中: {fps:.1f} FPS")
                self.frame_count = 0
                self.last_time = current_time
                
        except Exception as e:
            rospy.logerr(f"处理图像时出错: {e}")
    
    def process_image(self, frame):
        """子类需要重写这个方法"""
        return frame

class QRCodeDetector(ROS2OPENCV):
    def __init__(self, node_name):
        super(QRCodeDetector, self).__init__(node_name)
        
        # 初始化OpenCV QR码检测器
        self.detector = cv2.QRCodeDetector()
        
        # 窗口管理
        self.first_frame = True
        self.window_created = False
        
        # 参数配置
        self.rotate_image = rospy.get_param('~rotate_image', False)
        self.show_markers = rospy.get_param('~show_markers', True)
        
        # 发布检测结果
        self.result_pub = rospy.Publisher("/qrcode/detections", String, queue_size=10)
        self.coords_pub = rospy.Publisher("/qrcode/coordinates", Float32MultiArray, queue_size=10)
        self.node_info_pub = rospy.Publisher("/qrcode/node_info", String, queue_size=10)  # 新增：节点信息发布器
        
        # 统计信息
        self.total_detections = 0
        self.last_qr_data = None
        self.detection_history = {}  # 存储检测历史
        
        # 节点信息相关
        self.node_name = node_name
        self.start_time = rospy.Time.now()
        
        rospy.loginfo("QR码检测器启动")
    
    def process_image(self, frame):
        """处理图像，检测QR码"""
        try:
            # 如果是第一帧，创建窗口
            if self.first_frame and not self.window_created:
                cv2.namedWindow("QR Code Detection", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("QR Code Detection", 800, 600)
                self.window_created = True
                rospy.loginfo("OpenCV窗口已创建")
            
            # 更新第一帧标志
            if self.first_frame:
                self.first_frame = False
            
            # 保存原始帧用于显示原始图像
            original_frame = frame.copy()
            
            # 图像预处理
            if self.rotate_image:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
                original_frame = frame.copy()
            
            # 转换为灰度图
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 显示原始图像和处理后图像的对比
            debug_frame = frame.copy()
            
            # 检测QR码
            data, bbox, straight_qrcode = self.detector.detectAndDecode(frame)
            
            detection_count = 0
            valid_qrcodes = []
            
            # 如果有检测到QR码
            if data is not None and len(data) > 0:
                detection_count = 1
                self.total_detections += 1
                
                # 保存检测到的数据
                if bbox is not None and len(bbox) > 0:
                    qr_info = {
                        'data': data,
                        'bbox': bbox,
                        'straight_qrcode': straight_qrcode
                    }
                    valid_qrcodes.append(qr_info)
                    
                    # 记录检测历史
                    if data not in self.detection_history:
                        self.detection_history[data] = 0
                    self.detection_history[data] += 1
                    
                    # 发布文本结果
                    result = String()
                    result.data = f"QR Code: {data}"
                    self.result_pub.publish(result)
                    
                    # 计算中心点
                    bbox_points = bbox[0].astype(int)
                    center_x = np.mean(bbox_points[:, 0])
                    center_y = np.mean(bbox_points[:, 1])
                    
                    # 发布坐标
                    coords = Float32MultiArray()
                    coords.data = [center_x, center_y, len(data)]
                    self.coords_pub.publish(coords)
                    
                    # 记录当前检测到的QR码数据
                    self.last_qr_data = data
                    
                    # 发布节点信息 - 新增
                    self.publish_node_info(data, center_x, center_y)
                
            # 显示标记
            if self.show_markers:
                self._draw_qr_markers(frame, valid_qrcodes)
                self._draw_qr_markers(debug_frame, valid_qrcodes)  # 也在debug frame上绘制
                self._display_info(frame, detection_count)
            
            # 创建对比视图
            # 1. 原始图像
            cv2.putText(original_frame, "ORIGINAL", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 2. 灰度图像
            gray_display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.putText(gray_display, "GRAYSCALE", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 3. 检测结果
            cv2.putText(debug_frame, "DETECTION RESULT", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 4. 信息面板
            info_panel = np.zeros((300, 400, 3), dtype=np.uint8)
            self._draw_info_panel(info_panel, detection_count, valid_qrcodes)
            
            # 获取原始图像尺寸
            height, width = original_frame.shape[:2]
            
            # 调整所有图像到相同尺寸
            target_size = (width, height)
            gray_display_resized = cv2.resize(gray_display, target_size)
            debug_frame_resized = cv2.resize(debug_frame, target_size)
            info_panel_resized = cv2.resize(info_panel, target_size)
            
            # 垂直拼接：原始 + 灰度
            top_row = np.hstack((original_frame, gray_display_resized))
            
            # 底部行：检测结果 + 信息面板
            bottom_row = np.hstack((debug_frame_resized, info_panel_resized))
            
            # 最终图像
            final_display = np.vstack((top_row, bottom_row))
            
            # 显示窗口
            cv2.imshow("QR Code Detection", final_display)
            key = cv2.waitKey(1)
            
            # 处理按键
            if key == ord('q'):
                rospy.signal_shutdown("用户请求退出")
            elif key == ord('s'):
                # 保存当前帧
                timestamp = rospy.Time.now().to_sec()
                filename = f"/tmp/qrcode_detection_{timestamp:.0f}.jpg"
                cv2.imwrite(filename, final_display)
                rospy.loginfo(f"已保存图像到: {filename}")
            elif key == ord('c'):
                # 清空检测历史
                self.detection_history.clear()
                rospy.loginfo("检测历史已清空")
            

            return frame
            
        except Exception as e:
            rospy.logerr(f"处理图像时出错: {e}")
            import traceback
            rospy.logerr(traceback.format_exc())
            return frame
    
    def publish_node_info(self, qr_data, center_x, center_y):
        """发布节点信息 - 新增方法"""
        try:
            # 计算节点运行时间
            current_time = rospy.Time.now()
            uptime = current_time - self.start_time
            uptime_sec = uptime.to_sec()
            
            # 创建信息字符串
            node_info = f"Node: {self.node_name}\n"
            node_info += f"Uptime: {uptime_sec:.1f}s\n"
            node_info += f"Frame count: {self.frame_count}\n"
            node_info += f"Total detections: {self.total_detections}\n"
            node_info += f"Unique codes: {len(self.detection_history)}\n"
            node_info += f"Last QR data: {qr_data}\n"
            node_info += f"Position: ({center_x:.1f}, {center_y:.1f})\n"
            node_info += f"Timestamp: {current_time.to_sec():.3f}"
            
            # 创建并发布消息
            info_msg = String()
            info_msg.data = node_info
            self.node_info_pub.publish(info_msg)
            
            # 同时打印到日志
            rospy.loginfo(f"发布节点信息: {qr_data}")
            
        except Exception as e:
            rospy.logerr(f"发布节点信息时出错: {e}")
    
    def _draw_info_panel(self, panel, detection_count, qrcodes):
        """在信息面板上绘制详细信息"""
        try:
            y_offset = 30
            line_height = 25
            
            # 标题
            cv2.putText(panel, "QR CODE DETECTOR INFO", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            y_offset += line_height * 2
            
            # 基本统计
            cv2.putText(panel, f"Frame Count: {self.frame_count}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height
            
            cv2.putText(panel, f"QR Codes in View: {detection_count}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height
            
            cv2.putText(panel, f"Total Detections: {self.total_detections}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height
            
            cv2.putText(panel, f"Unique Codes Found: {len(self.detection_history)}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height
            
            # 节点运行时间
            uptime = rospy.Time.now() - self.start_time
            uptime_sec = uptime.to_sec()
            cv2.putText(panel, f"Uptime: {uptime_sec:.1f}s", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height
            
            last_data = self.last_qr_data if self.last_qr_data else 'None'
            display_data = last_data[:30] + "..." if len(last_data) > 30 else last_data
            cv2.putText(panel, f"Last Data: {display_data}", 
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            y_offset += line_height * 2
            
            # 检测到的QR码详细信息
            if qrcodes:
                cv2.putText(panel, "DETECTED QR CODE:", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
                y_offset += line_height
                
                for qr in qrcodes:
                    # 显示数据
                    data_display = qr['data'][:40] + "..." if len(qr['data']) > 40 else qr['data']
                    cv2.putText(panel, f"Data: {data_display}", (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                    y_offset += line_height
                    
                    # 显示检测次数
                    if qr['data'] in self.detection_history:
                        count = self.detection_history[qr['data']]
                        cv2.putText(panel, f"Times detected: {count}", (20, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                        y_offset += line_height
                        
                    # 显示节点信息提示
                    cv2.putText(panel, "Node info published!", (20, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    y_offset += line_height
            else:
                cv2.putText(panel, "NO QR CODE DETECTED", (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
                y_offset += line_height
            
            y_offset += line_height
            cv2.putText(panel, "CONTROLS:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            y_offset += line_height
            
            controls = [
                "Q: Quit",
                "S: Save Image",
                "C: Clear History"
            ]
            
            for control in controls:
                cv2.putText(panel, control, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y_offset += line_height
            
            # 发布信息说明
            y_offset += line_height
            cv2.putText(panel, "PUBLISHING INFO:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += line_height
            
            topics = [
                "/qrcode/detections",
                "/qrcode/coordinates",
                "/qrcode/node_info"
            ]
            
            for topic in topics:
                cv2.putText(panel, topic, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 255), 1)
                y_offset += line_height
            
        except Exception as e:
            rospy.logwarn(f"绘制信息面板时出错: {e}")
    
    def _draw_qr_markers(self, frame, qrcodes):
        """绘制所有检测到的QR码标记"""
        for qr in qrcodes:
            try:
                bbox = qr['bbox'][0].astype(int)
                data = qr['data']
                
                # 绘制边界框
                for i in range(len(bbox)):
                    p1 = tuple(bbox[i])
                    p2 = tuple(bbox[(i + 1) % len(bbox)])
                    cv2.line(frame, p1, p2, (0, 255, 0), 2)
                
                # 计算中心点
                center_x = np.mean(bbox[:, 0])
                center_y = np.mean(bbox[:, 1])
                center = (int(center_x), int(center_y))
                
                # 标记中心点
                cv2.circle(frame, center, 5, (0, 0, 255), -1)
                
                # 显示数据（缩短显示）
                display_data = data[:20] + "..." if len(data) > 20 else data
                cv2.putText(frame, f"QR: {display_data}", 
                           (bbox[0][0], bbox[0][1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # 绘制角点编号
                for i, corner in enumerate(bbox):
                    cv2.circle(frame, tuple(corner), 3, (255, 0, 0), -1)
                    cv2.putText(frame, str(i), tuple(corner),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                
                # 添加"已发布"提示
                cv2.putText(frame, "INFO PUBLISHED", (center[0]-50, center[1]-20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # 如果有解析后的QR码图像，可以显示在旁边
                if qr['straight_qrcode'] is not None:
                    qr_size = 100
                    qr_display = cv2.resize(qr['straight_qrcode'], (qr_size, qr_size))
                    qr_display_color = cv2.cvtColor(qr_display, cv2.COLOR_GRAY2BGR)
                    
                    # 将QR码缩略图放在右上角
                    h, w = frame.shape[:2]
                    frame[10:10+qr_size, w-qr_size-10:w-10] = qr_display_color
                    
            except Exception as e:
                rospy.logwarn(f"绘制QR码标记时出错: {e}")
    
    def _display_info(self, frame, detection_count):
        """在图像上显示统计信息"""
        try:
            # 基本信息
            info_text = [
                f"Frame: {self.frame_count}",
                f"QR Codes: {detection_count}",
                f"Total: {self.total_detections}",
                f"Unique: {len(self.detection_history)}"
            ]
            
            # 如果有检测到数据，显示最后的数据
            if self.last_qr_data:
                short_data = self.last_qr_data[:15] + "..." if len(self.last_qr_data) > 15 else self.last_qr_data
                info_text.append(f"Last: {short_data}")
                info_text.append("Info Published!")
            
            # 创建半透明背景
            overlay = frame.copy()
            height = 160 if self.last_qr_data else 105
            cv2.rectangle(overlay, (5, 5), (300, height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            
            # 显示文本
            y_offset = 30
            for text in info_text:
                cv2.putText(frame, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 25
            
        except Exception as e:
            rospy.logwarn(f"显示信息时出错: {e}")

if __name__ == '__main__':
    try:
        detector = QRCodeDetector('qrcode_detector')
        rospy.loginfo("QR码检测器节点已启动，按Ctrl+C退出")
        rospy.loginfo("显示窗口已创建，请查看QR Code Detection窗口")
        rospy.loginfo("按 'q' 退出，按 's' 保存当前图像，按 'c' 清空检测历史")
        rospy.loginfo("检测到二维码时会发布节点信息到 /qrcode/node_info 话题")
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("节点已关闭")
    finally:
        cv2.destroyAllWindows()
