import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
import math
import time

class PIDController(Node):
    def __init__(self):
        super().__init__('pid_speed_controller')

        self.setpoint = 0.35  # meters
        self.kp = 0.7
        self.ki = 0.001
        self.kd = 0.015

        self.prev_error = 0.0
        self.integral = 0.0
        self.last_time = self.get_clock().now()

        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            10
        )

        self.publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        self.timer = self.create_timer(0.1, self.control_loop)  # 10Hz
        self.current_distance = None

        self.get_logger().info("PID Controller Node has been started")

    def scan_callback(self, msg):
        distance = msg.ranges[0]
        if math.isfinite(distance):
            #self.get_logger().warn("All good")  #debugging
            self.current_distance = distance
        else:
            self.get_logger().warn("LIDAR reading is invalid")

    def control_loop(self):
        if self.current_distance is None:
            return

        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now

        error = self.current_distance - self.setpoint 
        self.integral += max(min(self.integral, 0.01), -0.01)
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        self.prev_error = error

        #limit integral term to prevent windup
        # if i_term > 0.1:
        #     i_term = 0.1
        # elif i_term < -0.1:
        #     i_term = -0.1

        p_term = self.kp * error
        i_term = self.ki * self.integral
        d_term = self.kd * derivative

        if abs(error) < 0.005:
            control = 0.00
            self.get_logger().info(f"Reached")
        else:
            control = p_term + i_term + d_term
            control = max(min(control, 0.15), -0.15)
            # if control<0.005 and control>-0.005:
            #     control = 0.0

        

        twist = Twist()
        twist.linear.x = control
        self.publisher.publish(twist)

        self.get_logger().info(f"pterm {self.kp*error:.3f}, iterm: {self.ki*self.integral:.3f}, dterm: {self.kd *derivative:.3f}")
        self.get_logger().info(f"Distance: {self.current_distance:.3f}, Error: {error:.3f}, Output: {control:.3f}")

def main(args=None):
    rclpy.init(args=args)
    node = PIDController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

