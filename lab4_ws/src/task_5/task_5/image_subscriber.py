import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import BoundingBox2D
from cv_bridge import CvBridge
import cv2 as cv
import numpy as np

class ImageSubscriber(Node):

    def __init__(self):
        super().__init__('object_detector')
        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image,'/video_data',self.detector,10)
        self.bbox_pub = self.create_publisher(BoundingBox2D, '/bbox', 10)


    def detector(self, msg):
        self.get_logger().info('Receiving video frame')
        params = cv.SimpleBlobDetector_Params()
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        #gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        blur = cv.GaussianBlur(hsv, (7,7), 0)
        hsv_mask = cv.inRange(blur, (0,110,185), (6,205,255))
        #hsv[...,2] = cv.equalizeHist(hsv[...,2])

        kernel = np.ones((11, 11), np.uint8)
        kernel1 = np.ones((9, 9), np.uint8)
        hsv_mask = cv.morphologyEx(hsv_mask, cv.MORPH_OPEN, kernel)
        #hsv_mask = cv.morphologyEx(hsv_mask, cv.MORPH_CLOSE, kernel)

        blur2 = cv.GaussianBlur(hsv_mask, (9,9), 0)
        edges = cv.Canny(blur2, 190, 200)
        contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        bounding_boxes = []
        if contours:
            largest_contour = max(contours, key=cv.contourArea)
        
            
            # peri = cv.arcLength(contour, True)
            # approx = cv.approxPolyDP(contour, 0.04 * peri, True)

            # # A triangle has 3 vertices
            # if len(approx) != 3:
            #     continue
            # M = cv.moments(largest_contour)
            # if M["m00"] != 0:
            #     cx = int(M['m10']/M['m00'])
            #     cy = int(M['m01']/M['m00'])
            # else:
            #     cx, cy = 0, 0  # fallback if division by zero
            x, y, w, h = cv.boundingRect(largest_contour)
            bounding_boxes.append((x, y, w, h))
            for (x, y, w, h) in bounding_boxes:
                bbox_msg = BoundingBox2D()
                bbox_msg.center.position.x = x + w / 2
                bbox_msg.center.position.y = y + h / 2
                bbox_msg.size_x = float(w)
                bbox_msg.size_y = float(h)
                self.bbox_pub.publish(bbox_msg)
                cx = int(bbox_msg.center.position.x)
                cy = int(bbox_msg.center.position.y)

                cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
                # Prepare label text
                text1 = f"Centroid: ({cx}, {cy})"
                text2 = f"Size: {w}x{h}px"

                # Draw text on frame
                cv.putText(frame, text1, (0, 20),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv.putText(frame, text2, (0, 20 + 20),
                        cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        
        # Display the image in a window
        cv.imshow("Original feed", frame)
        #cv.imshow("mask1", hsv_mask)
        #cv.imshow("edges", edges)
        #cv.imshow("detected", im_with_keypoints)
        key = cv.waitKey(1)
        if key == ord('q'): # ESC key to exit
           cv.destroyAllWindows()
           rclpy.shutdown()



def main(args=None):
    rclpy.init(args=args)
    node = ImageSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
