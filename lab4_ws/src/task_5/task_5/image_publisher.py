
import rclpy
from rclpy.node import Node

from std_msgs.msg import Int32
from sensor_msgs.msg import Image
import numpy as np
import cv2 as cv
from cv_bridge import CvBridge    # Convert ROS2 <--> cv2 image type
from ament_index_python.packages import get_package_share_directory
import os

class ImagePublisher(Node):

    def __init__(self):
        super().__init__('image_publisher')
        self.bridge = CvBridge()
        self.publisher_ = self.create_publisher(Image, '/video_data', 10)

        video_path = os.path.join(get_package_share_directory('task_5'),'resource', 'lab4_video.avi')
                                  
        self.cap = cv.VideoCapture(video_path)
        if not self.cap.isOpened(): #stop here if no video
            self.get_logger().error(f"Could not open video file: {video_path}")
            return
        
        fps = self.cap.get(cv.CAP_PROP_FPS)  #extract frames per second
        self.timer = self.create_timer(1.0 / fps, self.timer_callback)


    def timer_callback(self):
        success, frame = self.cap.read()
        if not success: #no frame captured
            print("Can't receive frame (stream end?). Exiting ...")
            self.cap.release()
            self.destroy_timer(self.timer)
            return
    
        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        self.publisher_.publish(msg)
        #self.get_logger().info('Published')



def main(args=None):
    rclpy.init(args=args)
    node = ImagePublisher()
    rclpy.spin(node)
    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

