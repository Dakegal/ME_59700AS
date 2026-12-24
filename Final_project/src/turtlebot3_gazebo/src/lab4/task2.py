#!/usr/bin/env python3

import time
import rclpy
from rclpy.node import Node
from rclpy.time import Duration

import os
from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation as R

import math
import matplotlib.pyplot as plt
import numpy as np
import heapq
import yaml
import cv2
from PIL import Image, ImageOps
# Import other python packages that you think necessary

import matplotlib.pyplot as plt
plt.ion()    # turn on interactive mode



class Task2(Node):
    """
    Environment localization and navigation task.
    """
    def __init__(self):
        super().__init__('task2_node')
        #time.sleep(1)  # wait for other nodes to start
        #self.start_time = self.get_clock().now()
        #self.startup_delay = 50.0
        self.timer = self.create_timer(0.1, self.timer_cb)
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, 'global_plan', 10)
        self.map_pub = self.create_publisher(OccupancyGrid, '/map', 10)

        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.__goal_pose_cbk, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.__ttbot_pose_cbk, 10)
        #time.sleep(5) #wait for ttbot to stabilize
        self.create_subscription(LaserScan, '/scan', self.map_update_callback, 10)

        self.grid, self.origin_x, self.origin_y, self.resolution, self.limits = self.yaml_to_grid('map')
        self.nav_map = cv2.dilate(self.grid, np.ones((9,9), np.uint8))
       
        self.tf_buffer = Buffer() #(cache_time= Duration(seconds=5))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.ttbot_pose = None
        self.have_pose = False
        self.goal_pose = None
        self.have_goal = False
        self.enable_nav = False
        self.navigating = False
        self.have_path = False
        self.new_obstacle = False
        self.enabled_scan = False
        # if not hasattr(self, "fig"):
        #         self.fig, self.ax = plt.subplots(figsize=(8, 5))
        #         self.img = self.ax.imshow(self.nav_map, cmap='jet', origin='upper')
        #         self.ax.axis('off')
        # else:
        #         self.img.set_data(self.nav_map)
        # Fill in the initialization member variables that you need


    def timer_cb(self):
        self.get_logger().info('Task2 node is alive.', throttle_duration_sec=5)
        if not self.have_pose or not self.have_goal:
            self.get_logger().info("No goal or pose", throttle_duration_sec = 3)
            return
        self.enabled_scan = True
        #Compute path if no path or goal change or obstacle detected on path.
        if not self.have_path or self.goal_changed or self.new_obstacle:
            start = self.world_to_map(self.ttbot_pose.position.x, self.ttbot_pose.position.y)
            goal = self.world_to_map(self.goal_pose.pose.position.x, self.goal_pose.pose.position.y)
            self.path = self.astar(self.nav_map, start, goal)
            
            if self.path:
                self.publish_path(self.path)
                self.enable_nav = True
                self.have_path = True
                self.goal_changed = False
                self.new_obstacle = False
                self.current_path_index = 0

        #Navigate to path
        if self.enable_nav: 
            speed, angle, done = self.follow_path(self.path)
            if done:
                self.enable_nav = False
                self.have_path = False
                self.have_goal = False
            #self.get_logger().info(f"navigating now, speed {speed} and angle {angle}")
            self.move_ttbot(speed, angle)
        #Invalidate path if obstacle detected 
        # Feel free to delete this line, and write your algorithm in this callback function

    def __ttbot_pose_cbk(self, msg: PoseWithCovarianceStamped):
        self.ttbot_pose = msg.pose  # PoseWithCovarianceStamped.pose is PoseWithCovariance, with .pose
        # If PoseWithCovarianceStamped, the nested .pose may differ; some message shapes may require msg.pose.pose
        # attempt to handle both shapes gracefully:
        try:
            # ROS2 standard PoseWithCovarianceStamped has .pose.pose
            candidate = msg.pose.pose
            self.ttbot_pose = candidate
        except Exception:
            # fallback to msg.pose
            self.ttbot_pose = msg.pose
        self.ryaw = self.yaw_from_quaternion(self.ttbot_pose.orientation)
        self.have_pose = True
        # ryaw = self.ttbot_pose.orientation.z
        # self.get_logger().info('ttbot_pose: {:.2f}, {:.2f}, {:.2f}'.format(
        #     self.ttbot_pose.position.x, self.ttbot_pose.position.y, self.ttbot_pose.orientation.z))
        # x, y = self.ttbot_pose.position.x, self.ttbot_pose.position.y
        # map_i, map_j = self.world_to_map(x, y)
        # self.get_logger().info('ttbot_map: {}, {}'.format(map_i, map_j))

    def __goal_pose_cbk(self, msg: PoseStamped):
        if self.have_goal and msg != self.goal_pose:
            self.goal_changed = True

        self.have_goal = True
        self.goal_pose = msg
        self.get_logger().info('goal_pose: {:.2f}, {:.2f}'.format(
            self.goal_pose.pose.position.x, self.goal_pose.pose.position.y))


    def yaw_from_quaternion(self,q):
        """
        q = geometry_msgs/Quaternion
        """
        x, y, z, w = q.x, q.y, q.z, q.w

        # yaw (rotation around Z)
        siny_cosp = 2 * (w*z + x*y)
        cosy_cosp = 1 - 2 * (y*y + z*z)
        return math.atan2(siny_cosp, cosy_cosp)

    #conversions
    def world_to_map(self, wx, wy):
        # j = column index, i = row index
        i = int(round((wx - self.origin_x) / self.resolution))
        j = int(round((wy - self.origin_y) / self.resolution))
        # flip y because image row 0 is top, world y increases upward
        j = self.nav_map.shape[0] - j - 1
        return i, j

    def map_to_world(self, i, j):
        # i = row, j = col
        wx = i * self.resolution + self.origin_x
        # flip back
        wy = (self.nav_map.shape[0] - j - 1) * self.resolution + self.origin_y
        return wx, wy

    def yaml_to_grid(self, map_name, package_name='turtlebot3_gazebo'):
        # Get absolute path to your package's share directory
        pkg_share = get_package_share_directory(package_name)
        map_yaml_path = os.path.join(pkg_share, 'maps', map_name + '.yaml')
        with open(map_yaml_path, 'r') as file:
            map_df = yaml.safe_load(file)

        im = Image.open(os.path.join(pkg_share, 'maps', map_df['image']))
        im = ImageOps.grayscale(im)
        im_array = np.array(im, dtype=np.uint8)

        width, height = im.size
        origin_x = float(map_df["origin"][0])
        origin_y = float(map_df["origin"][1])
        resolution = float(map_df["resolution"])
        occ_tres = map_df["occupied_thresh"] * 255
        free_tres = map_df["free_thresh"] *255

        xmin = origin_x
        xmax = origin_x + width * resolution
        ymin = origin_y
        ymax = origin_y + height * resolution

        out_black = np.where(im_array <= free_tres, 255,0)
        out_white = np.where(im_array >= occ_tres, 255, 0)

        frac_black = float(np.count_nonzero(out_black) / out_black.size)
        frac_white = float(np.count_nonzero(out_white) / out_white.size)

        if 0.0005 < frac_black < 0.6 and frac_black <= frac_white:
            out = out_black
        elif 0.0005 < frac_white < 0.6 and frac_white < frac_black:
            out = out_white
        else:
            # fallback: use black-occupied interpretation if ambiguous
            out = out_black
        
        grid = np.array(out, dtype=np.uint8)
        #grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))

        return grid, origin_x, origin_y, resolution, [xmax, ymax]
    
    class Node:
        def __init__(self, x, y, parent=None):
            self.x = x
            self.y = y
            self.parent = parent
            self.cost = 0.0

    def astar(self, grid, start, goal):
        #self.get_logger().info(f"start grid = {start}, goal grid = {goal}")

        gx, gy = map(int, goal)
        rx, ry = map(int, start)
        #self.get_logger().info(f"start grid = {rx,ry}, goal grid = {gx,gy}")
        if grid[gy, gx] != 0:
            closest = None
            best_d = float('inf')

            h, w = grid.shape
            for y in range(h):
                for x in range(w):
                    if grid[y, x] == 0:  # free cell
                        d = (x - gx) ** 2 + (y - gy) ** 2
                        if d < best_d:
                            best_d = d
                            closest = (x, y)

            if closest is None:
                self.get_logger().warn("[A*] No goal cell exists in the entire grid!")
                return None

            goal = closest

        if grid[ry, rx] != 0:
            closest = None
            best_d = float('inf')

            h, w = grid.shape
            for y in range(h):
                for x in range(w):
                    if grid[y, x] == 0:  # free cell
                        d = (x - gx) ** 2 + (y - gy) ** 2
                        if d < best_d:
                            best_d = d
                            closest = (x, y)

            if closest is None:
                self.get_logger().warn("[A*] No start cell exists in the entire grid!")
                return None

            start = closest

        

        def h(a, b):
            return abs(a[0]-b[0]) + abs(a[1]-b[1])

        open_set = []
        heapq.heappush(open_set, (0 + h(start, goal), 0, start))

        came_from = {}
        gscore = {start: 0}

        neighbors = [
            (1,0),(-1,0),(0,1),(0,-1),
            (1,1),(1,-1),(-1,1),(-1,-1)
        ]

        while open_set:
            _, cost, current = heapq.heappop(open_set)

            if current == goal:
                # reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path = path[::-1]
                
                # # Visualize path on grid
                # vis = self.nav_map.copy().astype(np.uint8)
                # for px, py in path:
                #     vis[py, px] = 150  # highlight path
                # cv.imshow("A* Path", vis)
                # cv.waitKey(1000)  # display for 1 second
                
                return path

            cx, cy = current

            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy

                if nx < 0 or ny < 0 or nx >= grid.shape[1] or ny >= grid.shape[0]:
                    continue

                if grid[ny, nx] != 0:
                    continue

                step_cost = 1.414 if dx != 0 and dy != 0 else 1.0
                new_cost = cost + step_cost

                if (nx, ny) not in gscore or new_cost < gscore[(nx, ny)]:
                    gscore[(nx, ny)] = new_cost
                    heapq.heappush(open_set, (new_cost + h((nx, ny), goal), new_cost, (nx, ny)))
                    came_from[(nx, ny)] = current

        return None



    '''
    def RRT_star(self, start, goal, max_iters=1000, step_size=5, goal_sample_rate=0.1):
        self.planning = True
        sx,sy = self.world_to_map(start.x, start.y)
        gx,gy = self.world_to_map(goal.x, goal.y)
        free_cells = np.argwhere(self.nav_map == 0)

        self.get_logger().info(f"RRT*: start=({sx},{sy}), goal=({gx},{gy})")

        min_x, min_y = 0, 0
        max_x, max_y = self.nav_map.shape[1], self.nav_map.shape[0]

        nodes = []
        start_node = self.Node(sx, sy)
        goal_node = self.Node(gx, gy)
        nodes.append(start_node)
        best_goal_node = None
        for i in range(max_iters):
            if np.random.rand() < goal_sample_rate:
                sample_x, sample_y = gx, gy
            else:
                idx = np.random.randint(0, len(free_cells))
                sample_y, sample_x = free_cells[idx]
                # sample_x = np.random.randint(min_x, max_x)
                # sample_y = np.random.randint(min_y, max_y)
                

            nearest_node = min(nodes, key=lambda node: math.hypot(node.x - sample_x, node.y - sample_y))
            theta = math.atan2(sample_y - nearest_node.y, sample_x - nearest_node.x)
            new_x = int(nearest_node.x + step_size * math.cos(theta))
            new_y = int(nearest_node.y + step_size * math.sin(theta))
            new_node = self.Node(new_x, new_y, nearest_node)
            #self.get_logger().info(f"RRT*: Try {new_x}, {new_y})")
            if self.check_collision(nearest_node, new_node):
                #self.get_logger().info(f"Collision detected at iter {i}")
                continue
            new_node.cost = nearest_node.cost + math.hypot(new_x - nearest_node.x, new_y - nearest_node.y)
            
            #find the better parent
            neighbors = [node for node in nodes if math.hypot(node.x - new_x, node.y - new_y) < step_size * 2]
            best_parent = nearest_node
            best_cost = new_node.cost
            for neighbor in neighbors:
                cost = neighbor.cost + math.hypot(neighbor.x - new_x, neighbor.y - new_y)
                if cost < best_cost and not self.check_collision(neighbor, new_node):
                    best_parent = neighbor
                    best_cost = cost
            new_node.parent = best_parent
            new_node.cost = best_cost
            nodes.append(new_node)
            #optimize tree
            for neighbor in neighbors:
                if neighbor is new_node.parent:
                    continue
                if not self.check_collision(new_node, neighbor):
                    cost_through_new = new_node.cost + math.hypot(neighbor.x - new_x, neighbor.y - new_y)
                    if cost_through_new < neighbor.cost:
                        neighbor.parent = new_node
                        neighbor.cost = cost_through_new

            if math.hypot(new_x - gx, new_y - gy) <= step_size and not self.check_collision(new_node, goal_node):
                goal_node.parent = new_node
                goal_node.cost = new_node.cost + math.hypot(new_x - gx, new_y - gy)
                best_goal_node = goal_node
                #break
                if best_goal_node is None or goal_node.cost<best_goal_node.cost:
                    best_goal_node = goal_node
        
        if best_goal_node is None:
            return None #No path

        path = []
        cur = best_goal_node
        while cur is not None:
            path.append((cur.x, cur.y))
            cur = cur.parent
        path.reverse()

        return path
    '''

    def check_collision(self, node1, node2):
        #True is collision, false is free
        x1, y1 = node1.x, node1.y
        x2, y2 = node2.x, node2.y
        dx = x2 - x1
        dy = y2 - y1
        steps = int(max(abs(dx), abs(dy)))
        if steps == 0:
            return self.nav_map[y1, x1] == 255
        for i in range(steps + 1):
            t = i / steps
            x = int(round(x1 + t * dx))
            y = int(round(y1 + t * dy))
            if not (0 <= x < self.nav_map.shape[1] and 0 <= y < self.nav_map.shape[0]):
                #self.get_logger().info(f"Cout of range")
                return True
            if self.nav_map[y, x] != 0:
                #self.get_logger().info(f"path blocked at {x}, {y}")
                return True
        return False

    def path_segment_safe(self, path, current_index, check_ahead):
        if path is None or len(path) == 0:
            return False

        # Range of indices to check
        end_index = min(current_index + check_ahead, len(path))

        for i in range(current_index, end_index-1):
            x1, y1 = path[i]
            x2, y2 = path[i+1]

            if self.check_collision(self.Node(x1,y1), self.Node(x2,y2)):
                return False  # not safe

        return True #safe


    def map_update_callback(self, msg):

        #now = self.get_clock().now()
        #dt = (now - self.start_time).nanoseconds /1e9
        #self.get_logger().info(f'dt is {dt}')
        if self.enabled_scan == False:
            return
        
        if self.nav_map is None:
            return
        
        try:
            t = self.tf_buffer.lookup_transform(
                'map', msg.header.frame_id, msg.header.stamp
                )
        except Exception as e:
            #self.get_logger().error(f"Transform lookup failed: {e}")
            return
        
        angle = msg.angle_min
        for r in msg.ranges:
            if abs(angle) > math.pi / 2: 
                angle += msg.angle_increment
                continue
            if math.isinf(r) or math.isnan(r): 
                angle += msg.angle_increment
                continue
            if r < msg.range_min or r > msg.range_max:
                angle += msg.angle_increment
                continue
            # point in laser frame
            lx = r * math.cos(angle)
            ly = r * math.sin(angle)
            q = [t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w]
            yaw = R.from_quat(q).as_euler('xyz',degrees=False)[2]
            # laser origin in map frame:
            tx = t.transform.translation.x
            ty = t.transform.translation.y
            wx = (tx + (lx * math.cos(yaw) - ly * math.sin(yaw)))
            wy = (ty + (lx * math.sin(yaw) + ly * math.cos(yaw)))
            mx, my = self.world_to_map(wx, wy) # swapped to match image coords
            #points.append((mx, my))
            if (0 <= mx < self.nav_map.shape[1]) and (0 <= my < self.nav_map.shape[0]):
                self.grid[my,mx] = 100  # mark as occupied
                self.nav_map = cv2.dilate(self.grid, np.ones((9,9), np.uint8))
            angle += msg.angle_increment

        self.get_logger().info("Map updated with laser scan data.")
        # Update the occupancy grid map based on incoming data
        pass


    
    def follow_path(self, path, waypoint_threshold=0.2):
        if not path or len(path) == 0:
            self.get_logger().warn("No path to follow.")
            return None, None, True   # speed, ang, done

        if not hasattr(self, 'current_path_index'):
            self.current_path_index = 0

        if self.current_path_index >= len(path):
            #self.get_logger().info("Path completed.")
                return 0.0, 0.0, True

        if not self.path_segment_safe(path, self.current_path_index, check_ahead=10):
            self.get_logger().info("Not safe")
            self.new_obstacle = True
            self.enable_nav = False
            return 0.0, 0.0, False 

        # extract waypoint
        gx, gy = path[self.current_path_index+2 if self.current_path_index+2 < len(path) else self.current_path_index]
        gx, gy = self.map_to_world(gx, gy)
        # get robot pose
        ryaw = self.ryaw

        # distance to current waypoint
        dx = gx - self.ttbot_pose.position.x
        dy = gy - self.ttbot_pose.position.y
        dist = math.hypot(dx, dy)

#         self.get_logger().warn(
#         f"[FOLLOW] idx={self.current_path_index}/{len(path)}, "
#         f"goal=({gx:.2f},{gy:.2f}), "
#         f"dx={dx:.2f}, dy={dy:.2f}, dist={dist:.2f}"
# )
        #self.get_logger().info(f"Distance to waypoint {self.current_path_index}: {dist:.2f} m") 
        # if close enough, move to next waypoint
        if dist < waypoint_threshold:
            self.current_path_index += 1
            if self.current_path_index >= len(path):
                self.get_logger().info("Reached final waypoint.")
                return 0.0, 0.0, True
            gx, gy = path[self.current_path_index]

        # into real world
        x_r = math.cos(ryaw) * dx + math.sin(ryaw) * dy
        y_r = -math.sin(ryaw) * dx + math.cos(ryaw) * dy

        # desired heading
        heading_error = math.atan2(y_r, x_r)

        lookahead = max(0.25, x_r)
        curvature = 0.0
        if lookahead > 0:
            curvature = 2.0 * y_r / (lookahead * lookahead + 1e-6)

        # controller parameters
        max_lin = 0.3
        max_ang = 0.5
        Kp_lin = 0.7
        Kp_ang = 0.4

        #turn in place do not backup
        if x_r < 0:
            speed = 0.0
            ang = Kp_ang * heading_error
            ang = max(-max_ang, min(max_ang, ang))
            return speed, ang, False
        
        # forward speed adjustment
        forward_gain = math.cos(heading_error)
        #if forward_gain >= 0.2:
        speed = Kp_lin * dist * forward_gain
        # else:
        #     speed =  dist

        speed = max(-max_lin, min(max_lin, speed))

        # angular velocity
        ang = speed * curvature + Kp_ang * heading_error
        ang *= (1.0 - 0.5 * abs(speed) / max_lin)
        ang = max(-max_ang, min(max_ang, ang))

        
        return speed, ang, False

    """
    def follow_path(self, path, waypoint_threshold=0.1):
        if not path or len(path) == 0:
            self.get_logger().warn("No path to follow.")
            return 0.0, 0.0, True   # speed, ang, done

        if not hasattr(self, 'current_path_index'):
            self.current_path_index = 0

        if self.current_path_index >= len(path):
            #self.get_logger().info("Path completed.")
                return 0.0, 0.0, True
        if not self.path_segment_safe(path, self.current_path_index):
            #self.get_logger().info("Here now")
            self.new_obstacle = True
            self.enable_nav = False
            return 0.0, 0.0, False 
        #self.new_obstacle = False
        self.navigating = True
        # extract waypoint
        gx, gy = path[self.current_path_index]
        gx, gy = self.map_to_world(gx, gy)
        # get robot pose
        ryaw =self.ryaw #self.ttbot_pose.orientation.z
        rx =self.ttbot_pose.position.x
        ry =self.ttbot_pose.position.y
        # distance to current waypoint
        dx = gx - rx
        dy = gy - ry
        dist = math.hypot(dx, dy)

        self.get_logger().warn(
        f"[FOLLOW] idx={self.current_path_index}/{len(path)}, "
        f"position = ({rx:.2f},{ry:.2f})"
        f"goal=({gx:.2f},{gy:.2f}), "
        f"dx={dx:.2f}, dy={dy:.2f}, dist={dist:.2f}"
)
        #self.get_logger().info(f"Distance to waypoint {self.current_path_index}: {dist:.2f} m") 
        # if close enough, move to next waypoint
        if dist < waypoint_threshold:
            self.current_path_index += 1
            if self.current_path_index >= len(path):
                self.navigating = False
                self.have_goal = False
                self.enable_nav = False
                self.get_logger().info("Reached final waypoint.")
                return 0.0, 0.0, True
            gx, gy = path[self.current_path_index]
            #return 0.0, 0.0, False

        # into real world
        x_r = math.cos(ryaw) * dx + math.sin(ryaw) * dy
        y_r = -math.sin(ryaw) * dx + math.cos(ryaw) * dy

        # desired heading
        heading_error = math.atan2(y_r, x_r)

        lookahead = max(0.25, x_r)
        curvature = 0.0
        if lookahead > 0:
            curvature = 2.0 * y_r / (lookahead * lookahead + 1e-6)

        # controller parameters
        max_lin = 0.3
        max_ang = 0.5
        Kp_lin = 1.5
        Kp_ang = 0.6

        #turn in place do not backup
        if x_r < 0:
            speed = 0.0
            ang = Kp_ang * heading_error
            ang = max(-max_ang, min(max_ang, ang))
            return speed, ang, False
        
        # forward speed adjustment
        forward_gain = math.cos(heading_error)
        #if forward_gain >= 0.2:
        speed = Kp_lin * dist * forward_gain

        speed = max(-max_lin, min(max_lin, speed))

        # angular velocity
        ang = Kp_ang * heading_error
        #ang *= (1.0 - 0.5 * abs(speed) / max_lin)
        ang = max(-max_ang, min(max_ang, ang))
        ang *= (1.0 - 0.5 * abs(speed) / max_lin)

        self.get_logger().warn(
        f"[FOLLOW] heading error {heading_error}, speed {speed} and angle {ang}")
        return speed, ang, False
    """
    def move_ttbot(self, speed, heading):
        cmd_vel = Twist()
        cmd_vel.linear.x = speed
        cmd_vel.angular.z = heading
        self.vel_pub.publish(cmd_vel)

    def publish_path(self, path):
        path_msg = Path()
        path_msg.header.frame_id = 'map'  
        path_msg.header.stamp = self.get_clock().now().to_msg()

        for x, y in path:
            x,y = self.map_to_world(x, y)
            pose = PoseStamped()
            pose.header.frame_id = 'map'
            pose.header.stamp = path_msg.header.stamp
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0
            # orientation can be default (no rotation)
            pose.pose.orientation.w = 1.0
            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)

    # Define function(s) that complete the (automatic) mapping task


def main(args=None):
    rclpy.init(args=args)

    task2 = Task2()

    try:
        rclpy.spin(task2)
    except KeyboardInterrupt:
        pass
    finally:
        task2.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()