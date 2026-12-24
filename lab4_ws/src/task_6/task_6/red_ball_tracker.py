import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import BoundingBox2D
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2 as cv
import numpy as np

class ImageSubscriber(Node):

    def __init__(self):
        super().__init__('red_ball_tracker')
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image,'/camera/image_raw',self.detector,10)
        #self.bbox_pub = self.create_publisher(BoundingBox2D, '/bbox', 10)
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.timer = self.create_timer(0.1, self.control_loop)  # 10Hz
        self.last_time = self.get_clock().now()
        self.prev_error_x = 0.0
        self.prev_error_y = 0.0
        self.integral_x = 0.0
        self.integral_y = 0.0

        #ball position in frame
        self.cx=None
        self.cy=None

        self.setpoint_x = None
        self.setpoint_y = None 
        self.kp = 0.3
        self.ki = 0.001
        self.kd = 0.015


    def detector(self, msg):
        #self.get_logger().info('Receiving video frame')  
        #params = cv.SimpleBlobDetector_Params()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        hsv_mask = cv.inRange(hsv, (0,150,90), (10,255,255))

        height, width, _ = frame.shape
        self.setpoint_x = width // 2
        self.setpoint_y = 2*height // 3
        #self.get_logger().info('setpoint_x: %d, setpoint_y: %d' % (self.setpoint_x, self.setpoint_y)) 
        
        #filtaring operations
        kernel = np.ones((5, 5), np.uint8)
        kernel1 = np.ones((15, 15), np.uint8)
        hsv_mask = cv.morphologyEx(hsv_mask, cv.MORPH_OPEN, kernel1)
        #hsv_mask = cv.morphologyEx(hsv_mask, cv.MORPH_CLOSE, kernel)

        #blur = cv.GaussianBlur(hsv_mask2, (5,5), 0)
        edges = cv.Canny(hsv_mask, 100, 200)
        contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        bounding_boxes = []
        if contours:
            largest_contour = max(contours, key=cv.contourArea)
            M = cv.moments(largest_contour)
            if M["m00"] != 0:
                self.cx = int(M['m10']/M['m00'])
                self.cy = int(M['m01']/M['m00'])
            else:
                self.cx, self.cy = None, None  # fallback if division by zero
                return
            x, y, w, h = cv.boundingRect(largest_contour)
            bounding_boxes.append((x, y, w, h))
            for (x, y, w, h) in bounding_boxes:
                cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv.circle(frame, (self.cx, self.cy), 5, (255, 0, 0), -1)
                # Prepare label text
                text1 = f"Centroid: ({self.cx}, {self.cy})"
                text2 = f"Size: {w}x{h}px"

                # Draw text on frame
                cv.putText(frame, text1, (0, 20),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv.putText(frame, text2, (0, 20 + 20),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        else:
            self.cx, self.cy = None, None  # No contours found

        
        #cv.moveWindow("Camera feed", 0, 0)
        cv.namedWindow("Camera", cv.WINDOW_NORMAL)
        cv.resizeWindow("Camera", 640, 320)
        cv.imshow("Camera", hsv_mask)

        cv.namedWindow("Camera feed", cv.WINDOW_NORMAL)
        cv.resizeWindow("Camera feed", 640, 320)
        cv.imshow("Camera feed", frame)
        
        key = cv.waitKey(1)
        if key == ord('q'): # ESC key to exit
           cv.destroyAllWindows()
           rclpy.shutdown()


    def control_loop(self):
            twist = Twist()

            if self.cx is None or self.cy is None:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.vel_pub.publish(twist)
                return

            now = self.get_clock().now()
            dt = (now - self.last_time).nanoseconds / 1e9
            self.last_time = now

            error_x = -self.cx + self.setpoint_x
            error_y = -self.cy + self.setpoint_y
            control_x = 0.0
            control_y = 0.0

            if abs(error_x) >50:
                self.integral_x += error_x * dt
                self.integral_x = max(min(self.integral_x, 0.01), -0.01)
                derivative_x = (error_x - self.prev_error_x) / dt if dt > 0 else 0.0
                self.prev_error_x = error_x
                p_term_x = self.kp * error_x
                i_term_x = self.ki * self.integral_x
                d_term_x = self.kd * derivative_x
                control_x = p_term_x + i_term_x + d_term_x
                control_x = max(min(control_x, 0.15), -0.15)

            if abs(error_y) >50:
                self.integral_y += error_y * dt
                self.integral_y = max(min(self.integral_y, 0.01), -0.01)
                derivative_y = (error_y - self.prev_error_y) / dt if dt > 0 else 0.0
                self.prev_error_y = error_y
                p_term_y = self.kp * error_y
                i_term_y = self.ki * self.integral_y
                d_term_y = self.kd * derivative_y
                control_y = p_term_y + i_term_y + d_term_y
                control_y = max(min(control_y, 0.15), -0.15)

            

            twist = Twist()
            twist.linear.x = control_y
            twist.angular.z = control_x
            self.vel_pub.publish(twist)



def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

# def detector(self, msg):
#         #self.get_logger().info('Receiving video frame')  
#         #params = cv.SimpleBlobDetector_Params()
#         frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
#         hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
#         hsv_mask_red = cv.inRange(hsv, (0,150,90), (10,255,255))  #red
#         hsv_mask_blue = cv.inRange(hsv, (105,150,70), (120,255,255)) #blue
#         hsv_mask_green = cv.inRange(hsv, (30,65,70), (100,255,255))

#         masks = [hsv_mask_green, hsv_mask_blue, hsv_mask_red]

#         height, width, _ = frame.shape
#         self.setpoint_x = width // 2
#         self.setpoint_y = 2*height // 3
#         #self.get_logger().info('setpoint_x: %d, setpoint_y: %d' % (self.setpoint_x, self.setpoint_y)) 
        
        
#         #filtaring operations
#         kernel = np.ones((5, 5), np.uint8)
#         kernel1 = np.ones((15, 15), np.uint8)

#         for i in masks:
#         hsv_mask_red = cv.morphologyEx(hsv_mask_red, cv.MORPH_OPEN, kernel1)
#         hsv_mask_blue = cv.morphologyEx(hsv_mask_blue, cv.MORPH_OPEN, kernel1)
#         hsv_mask_green = cv.morphologyEx(hsv_mask_green, cv.MORPH_OPEN, kernel1)
#         #hsv_mask = cv.morphologyEx(hsv_mask, cv.MORPH_CLOSE, kernel)

#         #blur = cv.GaussianBlur(hsv_mask2, (5,5), 0)
#         edges = cv.Canny(hsv_mask, 100, 200)
#         contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#         bounding_boxes = []
#         if contours:
#             largest_contour = max(contours, key=cv.contourArea)
#             M = cv.moments(largest_contour)
#             if M["m00"] != 0:
#                 self.cx = int(M['m10']/M['m00'])
#                 self.cy = int(M['m01']/M['m00'])
#             else:
#                 self.cx, self.cy = None, None  # fallback if division by zero
#                 return
#             x, y, w, h = cv.boundingRect(largest_contour)
#             bounding_boxes.append((x, y, w, h))
#             for (x, y, w, h) in bounding_boxes:
#                 cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
#                 cv.circle(frame, (self.cx, self.cy), 5, (255, 0, 0), -1)
#                 # Prepare label text
#                 text1 = f"Centroid: ({self.cx}, {self.cy})"
#                 text2 = f"Size: {w}x{h}px"

#                 # Draw text on frame
#                 cv.putText(frame, text1, (0, 20),
#                         cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
#                 cv.putText(frame, text2, (0, 20 + 20),
#                         cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
#         else:
#             self.cx, self.cy = None, None  # No contours found

#         cv.namedWindow("Camera", cv.WINDOW_NORMAL)
#         cv.resizeWindow("Camera", 640, 320)
#         cv.imshow("Camera", hsv_mask)

#         cv.namedWindow("Camera feed", cv.WINDOW_NORMAL)
#         cv.resizeWindow("Camera feed", 640, 320)
#         cv.imshow("Camera feed", hsv)

#         key = cv.waitKey(1)
#         if key == ord('q'): # ESC key to exit
#            cv.destroyAllWindows()
#            rclpy.shutdown()
