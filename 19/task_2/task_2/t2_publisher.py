# Copyright 2016 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node

from task_2_interfaces.msg import JointData


class MinimalPublisher(Node):

    def __init__(self):
        super().__init__('minimal_publisher')
        self.publisher_ = self.create_publisher(JointData, 'joint_topic', 10)
        timer_period = 5  # seconds
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.start_time = self.get_clock().now()     #get time at start

    def timer_callback(self):
        msg = JointData()
        elapsed_time_ns = (self.get_clock().now() - self.start_time).nanoseconds  #calculate time between start and this callback
        elapsed_time_s = (elapsed_time_ns/(10**9))

        msg.center.x = elapsed_time_s
        msg.center.y = 2 * elapsed_time_s
        msg.center.z = 0.5 * elapsed_time_s
        
        self.publisher_.publish(msg)
        self.get_logger().info(f"Publishing: center=({msg.center.x}, {msg.center.y}, {msg.center.z}), vel={msg.vel}")



def main(args=None):
    rclpy.init(args=args)

    minimal_publisher = MinimalPublisher()

    rclpy.spin(minimal_publisher)

    # Destroy the node explicitly
    # (optional - otherwise it will be done automatically
    # when the garbage collector destroys the node object)
    minimal_publisher.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
