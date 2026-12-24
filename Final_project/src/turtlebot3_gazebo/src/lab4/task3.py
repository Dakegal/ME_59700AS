#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

import os
from ament_index_python.packages import get_package_share_directory

from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist, PointStamped, PoseStamped, PoseWithCovarianceStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from nav_msgs.msg import Path
from cv_bridge import CvBridge
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
from rclpy.duration import Duration

import cv2 as cv
import numpy as np
import heapq
import math
import yaml
from PIL import Image as Im , ImageOps
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import label
import matplotlib.pyplot as plt
# Import other python packages that you think necessary


class Task3(Node):
    """
    Environment localization and navigation task.
    You can also inherit from Task 2 node if most of the code is duplicated
    """
    def __init__(self):
        super().__init__('task3_node')
        self.bridge = CvBridge()

        self.create_subscription(Image,'/camera/image_raw',self.detector,10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.__ttbot_pose_cbk, 10)
        self.create_subscription(LaserScan, '/scan', self.map_update_callback, 10)


        self.ball_publishers = {
            "red": self.create_publisher(PointStamped, "/red_pos", 10),
            "blue": self.create_publisher(PointStamped, "/blue_pos", 10),
            "green": self.create_publisher(PointStamped, "/green_pos", 10)     
        }
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, 'global_plan', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'markers', 10)

        self.grid, self.origin_x, self.origin_y, self.resolution, self.limits = self.yaml_to_grid('sync_classroom_map')
        self.nav_map = cv.dilate(self.grid, np.ones((9,9), np.uint8))
        self.explored_map = np.zeros_like(self.grid, dtype=np.uint8)

        # Compute viewpoints for maximum visibility
        self.free_cells = [(i,j) for j in range(self.nav_map.shape[0]) for i in range(self.nav_map.shape[1]) if self.nav_map[j,i]==0]
        self.viewpoints = self.generate_candidate_viewpoints()
        #self.get_logger().info(f"coverage computed for {len(self.viewpoints)} viewpoints.")
        self.coverage = {vp: self.visible_cells(*vp) for vp in self.viewpoints}
        #self.get_logger().info(f"coverage computed for {len(self.coverage)} viewpoints.")
        self.selected_viewpoints = self.greedy_visibility_cover(self.free_cells, self.coverage)
        self.publish_frontier_markers(self.viewpoints, self.selected_viewpoints)
        
        # Navigation state
        #self.nav_state = 'navigating' if self.selected_viewpoints else 'idle'
        self.current_vp_index = 0
        self.current_path = None
        self.rotation_accum = 0.0
        self.last_yaw = None

        self.timer = self.create_timer(0.1, self.timer_cb)
        self.tf_buffer = Buffer(cache_time=Duration(seconds=30.0)) #(cache_time= Duration(seconds=5))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.detected_points = {
        "red": None,
        "green": None,
        "blue": None
        }
        
        self.ball_candidate = None
        self.colors_found = set()


        self.have_pose = False
        self.ttbot_pose = None
        

        self.nav_state = "IDLE"
        self.remaining_viewpoints = []
        self.current_goal = None
        self.current_path = None

        self.enabled_scan = False

        
        # Fill in the initialization member variables that you need

    def timer_cb(self):
        self.get_logger().info('Task3 node is alive.', throttle_duration_sec=1)
        self.enabled_scan = True
    
        for color, point in self.detected_points.items():
            if point is None :
                continue
            if color in self.colors_found:
                continue
            
            try:

                t = self.tf_buffer.lookup_transform("map","camera_link", point.header.stamp)
                point_map = do_transform_point(point, t)
                self.get_logger().info(f"Detected {color} ball at camera frame: ({point.point.x:.2f}, {point.point.y:.2f}, {point.point.z:.2f})")
                
                #heading = math.atan2(self.ball_candidate.point.y - self.ttbot_pose.position.y, self.ball_candidate.point.x - self.ttbot_pose.position.x)
                #self.get_logger().info(f"Heading to ball: {math.degrees(heading):.2f} degrees")
        
            except Exception as e:
                #self.get_logger().error(f"Transform lookup failed: {e}")
                continue
            
            self.ball_candidate = point_map
            self.ball_color = color
            # dx = point_map.point.x - self.ttbot_pose.position.x
            # dy = point_map.point.y - self.ttbot_pose.position.y
            # dist = math.sqrt(dx * dx + dy * dy)

            # if dist > 3.0:
            #     self.ball_candidate = point_map
            #     self.ball_color = color
                
        # heading = math.atan2(self.ball_candidate.point.y - self.ttbot_pose.position.y, self.ball_candidate.point.x - self.ttbot_pose.position.x)
        # self.get_logger().info(f"Heading to ball: {math.degrees(heading):.2f} degrees")
        
        if not self.have_pose:
            self.get_logger().info('No pose yet.')
            return
        self.get_logger().info('nav state: '+self.nav_state, throttle_duration_sec=1)
        self.navigation_logic()

        # No need to update explored_map as it's not used for navigation

        # Feel free to delete this line, and write your algorithm in this callback function

    '''detection''' 
    def detector(self, msg):
        #self.get_logger().info('Receiving video frame')  
        #params = cv.SimpleBlobDetector_Params()
        #self.get_logger().info('detector is alive.', throttle_duration_sec=1)
        fx=1696.8026858
        camera_x = 960.5
        camera_y = 540.5
        ball_diameter = 0.3 #m

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.img_height, self.img_width = frame.shape[:2]
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        kernel1 = np.ones((15, 15), np.uint8)

        color_ranges = {
            "red":   ((0,150,90), (9,255,255)),
            "blue":  ((105,150,70), (120,255,255)),
            "green": ((30,65,70), (80,255,255))
        }


        positions = {}   
        masks = {}

        for color_name, (lower, upper) in color_ranges.items():

            # Create + clean mask
            mask = cv.inRange(hsv, lower, upper)
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel1)
            masks[color_name] = mask

            # Find contours
            contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            if not contours:
                positions[color_name] = None
                continue

            # Largest contour for that color
            contour = max(contours, key=cv.contourArea)
            if cv.contourArea(contour) < 9000:
                positions[color_name] = None
                continue

            M = cv.moments(contour)

            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                positions[color_name] = (cx, cy)
            else:
                positions[color_name] = None
                continue
            self.cx = cx
            self.cy = cy
            # Draw bounding box and centroid for that color
            x, y, w, h = cv.boundingRect(contour)
            diameter_in_pixel = max(w,h)
            estimated_diameter = diameter_in_pixel/fx
            Z= ball_diameter/estimated_diameter
            X = (cx - camera_x) * Z / fx
            Y = (cy - camera_y) * Z / fx
            if Z > 5.0: #ignore too far points
                self.detected_points[color_name] = None
                continue
            point = PointStamped()
            point.header.stamp = self.get_clock().now().to_msg()
            point.header.frame_id = "camera_link"  
            #Z camera is forward robot 
            point.point.x = Z
            point.point.y = X
            point.point.z = 0.0

            self.detected_points[color_name] = point
            
            cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
            cv.putText(frame, f"{color_name}: ({cx},{cy})", (x, y - 10),
            cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)


        #combined_preview = cv.hconcat([
        #     masks["red"],
        #     masks["green"],
        #     masks["blue"]
        # ])
        # cv.namedWindow("All Masks", cv.WINDOW_NORMAL)
        # cv.resizeWindow("All Masks", 640, 320)
        # cv.imshow("All Masks", combined_preview)

        cv.namedWindow("Frames", cv.WINDOW_NORMAL)
        cv.resizeWindow("Frames", 640, 320)
        cv.imshow("Frames", frame)

        key = cv.waitKey(1)
        if key == ord('q'): # ESC key to exit
           cv.destroyAllWindows()
           rclpy.shutdown()



    

    '''exploration'''
    def yaml_to_grid(self, map_name, package_name='turtlebot3_gazebo'):
        # Get absolute path to your package's share directory
        pkg_share = get_package_share_directory(package_name)
        map_yaml_path = os.path.join(pkg_share, 'maps', map_name + '.yaml')
        with open(map_yaml_path, 'r') as file:
            map_df = yaml.safe_load(file)

        im = Im.open(os.path.join(pkg_share, 'maps', map_df['image']))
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
        #remove unreacheable areas
        free_mask = (grid == 0)
        labels, num = label(free_mask, structure=np.ones((3, 3), dtype=int))
        start = labels[int(origin_x), int(origin_y)]
        grid[(grid == 0) & (labels != start)] = 255

        return grid, origin_x, origin_y, resolution, [xmax, ymax]
    
    def map_update_callback(self, msg):
        
        if self.enabled_scan == False:
            return
        # now = self.get_clock().now()
        # dt = (now - self.start_time).nanoseconds /1e9
        # #self.get_logger().info(f'dt is {dt}')
        # if dt < self.startup_delay:
        #     return
        
        if self.nav_map is None:
            return
        
        try:
            t = self.tf_buffer.lookup_transform(
                'map', msg.header.frame_id, msg.header.stamp
                )
        except Exception as e:
            #self.get_logger().error(f"Transform lookup failed: {e}")
            return
        self.get_logger().info('goty through')
        angle = msg.angle_min
        for r in msg.ranges:
            if abs(angle) > math.pi / 2: 
                angle += msg.angle_increment
                self.get_logger().info('skipping back angle')
                continue
            if math.isinf(r) or math.isnan(r): 
                angle += msg.angle_increment
                self.get_logger().info('skipping inf/nan')
                continue
            if r < msg.range_min or r > msg.range_max:
                angle += msg.angle_increment
                self.get_logger().info('skipping out of range')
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
                self.nav_map = cv.dilate(self.grid, np.ones((9,9), np.uint8))
            angle += msg.angle_increment
            
        self.get_logger().info('Map updated from laser scan.')
           
        
        pass
    
    def generate_candidate_viewpoints(self):
        viewpoints = []
        free = np.argwhere(self.nav_map == 0)
        h, w = self.nav_map.shape
        #points 25 cells apart
        for j in range(0,h,40):
            for i in range(0,w,40):
                if self.nav_map[j, i] == 0:  # free
                    #wx, wy = self.map_to_world(i, j)
                    viewpoints.append((i, j))
        
        idx = np.random.choice(len(free), size= len(viewpoints), replace=False)

        for k in idx:
            j, i = free[k]
            viewpoints.append((i,j))
            
        np.random.shuffle(viewpoints)

                
        return viewpoints


    def visible_cells(self, vi, vj,fov=np.deg2rad(60),max_range=5.0):
        #vi,vj = self.world_to_map(vi,vj)

        visible = set()
        max_range = int(max_range / self.resolution) 
        angles = np.linspace(0, 2*np.pi, 360)

        for a in angles:
            for r in range(max_range):#np.linspace(0, max_range,int(max_range / self.resolution)):
                # wx = vx + r * np.cos(a)
                # wy = vy + r * np.sin(a)
                i = int(vi + r * np.cos(a))
                j = int(vj + r * np.sin(a))

                #i, j = self.world_to_map(wx, wy)

                if not (0 <= j < self.nav_map.shape[0] and
                        0 <= i < self.nav_map.shape[1]):
                    break

                if self.nav_map[j, i] != 0:
                    break

                visible.add((i, j))

        # display = self.nav_map.copy()

        # # Mark visible cells with a special value
        # for (i, j) in visible:
        #     display[j, i] = 150  # 2 = visible

        # plt.imshow(display, origin='lower', cmap='jet')
        # plt.colorbar(label="0=free, 1=obstacle, 2=visible")
        # plt.title("Visible Cells")
        # plt.show()
        return visible
    
    
    
    def greedy_visibility_cover(self, free_cells, coverage):
        #vp is viewpoint, vis is visble cells from point
        uncovered = set(map(tuple, free_cells))
        selected = []

        og_coverage = coverage.copy()

        #self.get_logger().info("Starting greedy visibility cover...")
        while uncovered and len(selected) < 10:
            best_vp = None
            best_gain = 0

            for vp, vis in coverage.items():
                gain = len(vis & uncovered)
                if gain > best_gain:
                    best_gain = gain
                    best_vp = vp
                    #self.get_logger().info("here")

            if best_vp is None:
                #self.get_logger().info("No viewpoint provides additional coverage.")
                break
            
            selected.append(best_vp)
            newly_covered = coverage[best_vp] & uncovered
            uncovered -= newly_covered

            to_delete = []
            for vp, vis in coverage.items():
                if vp == best_vp:
                    to_delete.append(vp)
                    continue

                # if this viewpoint sees nothing new anymore
                if not (vis & uncovered):
                    to_delete.append(vp)

            for vp in to_delete:
                coverage.pop(vp)

        display = self.nav_map.copy()

        all_visible = set()
        for vp in selected:
            all_visible |= og_coverage[vp]

        # Mark visible cells 
        for (i, j) in all_visible:
            display[j, i] = 150  # 2 = visible
        for (i, j) in selected:
            display[j, i] = 0 

        plt.imshow(display, origin='lower', cmap='jet')
        plt.title("Visible Cells")
        plt.show()

        return selected
    
    class Node:
        def __init__(self, x, y, parent=None):
            self.x = x
            self.y = y
            self.parent = parent
            self.cost = 0.0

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
        #self.get_logger().info(f"Checking path safety from index {current_index} ahead {check_ahead} steps.")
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
    
    # def update_explored_from_camera(self,fov=np.deg2rad(60),max_range=4.0,angle_step=np.deg2rad(1)):
     
    #     h, w = self.nav_map.shape

    #     for a in np.arange(-fov / 2, fov / 2, angle_step):
    #         angle = self.ryaw + a
    #         r = 0.0

    #         while r < max_range:
    #             wx = self.ttbot_pose.position.x+ r * math.cos(angle)
    #             wy = self.ttbot_pose.position.y + r * math.sin(angle)

    #             gx,gy = self.world_to_map(wx,wy)
    #             # bounds check
    #             if gx < 0 or gy < 0 or gx >= w or gy >= h:
    #                 break

    #             # If occupied → mark and stop ray
    #             if self.nav_map[gy, gx] == 255:
    #                 self.explored_map[gy, gx] = 2
    #                 break

    #             # Otherwise mark as seen free
    #             self.explored_map[gy, gx] = 1

    #             r += self.resolution



    '''Path planning'''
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
    
    def yaw_from_quaternion(self,q):
        """
        q = geometry_msgs/Quaternion
        """
        x, y, z, w = q.x, q.y, q.z, q.w

        # yaw (rotation around Z)
        siny_cosp = 2 * (w*z + x*y)
        cosy_cosp = 1 - 2 * (y*y + z*z)
        return math.atan2(siny_cosp, cosy_cosp)

    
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
                #self.get_logger().warn("[A*] No goal cell exists in the entire grid!")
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

   
    def follow_path(self, path, waypoint_threshold=0.3):
        if not path or len(path) == 0:
            self.get_logger().warn("No path to follow.")
            return None, None, True   # speed, ang, done

        if not hasattr(self, 'current_path_index'):
            self.current_path_index = 0

        if self.current_path_index >= len(path):
            #self.get_logger().info("Path completed.")
                return 0.0, 0.0, True

        if not self.path_segment_safe(path, self.current_path_index, check_ahead=10):
            self.get_logger().info("Obstacle detected on path, replanning needed.")
            self.new_obstacle = True
            self.enable_nav = False
            return 0.0, 0.0, False 

        # extract waypoint
        gx, gy = path[self.current_path_index]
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
        max_lin = 0.6
        max_ang = 0.5
        Kp_lin = 0.5
        Kp_ang = 0.3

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
        #self.get_logger().info(f'Published path with {len(path)} points.')
    
    # def grid_to_world(self, gx, gy):
    #     wx = self.origin_x + gx * self.resolution
    #     wy = self.origin_y + gy * self.resolution
    #     return wx, wy
    
    # def world_to_map(self, wx, wy):
    #     gx = int((wx - self.origin_x) / self.resolution)
    #     gy = int((wy - self.origin_y) / self.resolution)
    #     return gx, gy
    
   
    
    def publish_frontier_markers(self, frontiers, centroids):
        markers = MarkerArray()
        marker_id = 0

        # Frontier points (small blue dots)
        frontier_marker = Marker()
        frontier_marker.header.frame_id = "map"
        frontier_marker.header.stamp = self.get_clock().now().to_msg()
        frontier_marker.ns = "frontiers"
        frontier_marker.id = marker_id
        marker_id += 1

        frontier_marker.type = Marker.POINTS
        frontier_marker.action = Marker.ADD
        frontier_marker.scale.x = 0.03   # point width
        frontier_marker.scale.y = 0.03   # point height
        frontier_marker.color.r = 0.0
        frontier_marker.color.g = 0.0
        frontier_marker.color.b = 1.0
        frontier_marker.color.a = 1.0

        # Add all frontier points
        for (x, y) in frontiers:
            p = Point()
            p.x, p.y = self.map_to_world(x, y)
            frontier_marker.points.append(p)

        markers.markers.append(frontier_marker)

        # Centroids (larger red spheres)
        for (cx, cy) in centroids:
            sphere = Marker()
            sphere.header.frame_id = "map"
            sphere.header.stamp = self.get_clock().now().to_msg()
            sphere.ns = "centroids"
            sphere.id = marker_id
            marker_id += 1

            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.scale.x = 0.07
            sphere.scale.y = 0.07
            sphere.scale.z = 0.07

            sphere.color.r = 1.0
            sphere.color.g = 0.0
            sphere.color.b = 0.0
            sphere.color.a = 1.0

            # Convert centroid to world coords
            sphere.pose.position.x, sphere.pose.position.y = self.map_to_world(cx, cy)
            sphere.pose.position.z = 0.05
            #self.get_logger().info(f"centroid at {sphere.pose.position.x},{sphere.pose.position.y}, or map {cx},{cy}")
            markers.markers.append(sphere)

        self.marker_pub.publish(markers)
    # Define function(s) that complete the (automatic) mapping task

    '''Navigation'''

    def navigation_logic(self):
        # Check for ball detection and prioritize approaching
        # if self.ball_candidate is not None and self.nav_state not in ["APPROACH_BALL", "ConFIRM_BALL"]:
        #     self.nav_state = "APPROACH_BALL"
        #     self.move_ttbot(0.0, 0.0)
        #     self.current_goal = None
        #     self.current_path = None
        #     return


        if self.nav_state == "IDLE":
            if not self.selected_viewpoints:
                return

            self.remaining_viewpoints = self.selected_viewpoints.copy()
            self.nav_state = "PLAN"
            return

        #Plan
        if self.nav_state == "PLAN" or self.new_obstacle:
            self.move_ttbot(0.0,0.0)
            
            if not self.remaining_viewpoints:
                self.nav_state = "DONE"
                return

            # Current robot cell
            ri, rj = self.world_to_map(self.ttbot_pose.position.x, self.ttbot_pose.position.y)

            # Pick closest viewpoint
            self.current_goal = min(self.remaining_viewpoints,key=lambda vp: ((vp[0] - ri)**2 + (vp[1] - rj)**2))

            start = (ri, rj)
            best_goal = None
            best_path = None
            best_cost = float('inf')

            for vp in sorted(self.remaining_viewpoints,key=lambda vp: ((vp[0] - ri)**2 + (vp[1] - rj)**2))[:4]:
                path = self.astar(self.nav_map, start, vp)

                if path is None or len(path) < 2:
                    continue  # unreachable

                cost = len(path)

                if cost < best_cost:
                    best_cost = cost
                    best_goal = vp
                    best_path = path

            # No reachable goals
            if best_goal is None:
                return

            self.current_goal = best_goal
            self.current_path = best_path
            self.publish_path(best_path)
            self.current_path_index = 0
            self.new_obstacle = False
            self.nav_state = "FOLLOW"
            return

        # FOLLOW
        if self.nav_state == "FOLLOW":
            v, w, done = self.follow_path(self.current_path)
            self.move_ttbot(v, w)

            if done:
                self.move_ttbot(0.0,0.0)
                self.nav_state = "ARRIVED"
            return

        # ---------- ARRIVED ----------
        if self.nav_state == "ARRIVED":
            # Remove visited viewpoint
            if self.current_goal in self.remaining_viewpoints:
                self.remaining_viewpoints.remove(self.current_goal)

            self.current_goal = None
            self.current_path = None
            self.nav_state = "SCAN"
            self.rotation_accum = 0.0
            self.last_yaw = self.ryaw
            return

        
        if self.nav_state == "SCAN":
            # Rotate at constant angular velocity

            if self.ball_candidate is not None:
                error = self.cx - self.img_width / 2

                if abs(error) < 20:  # centered
                    self.move_ttbot(0.0, 0.0)
                    self.ball_publishers[self.ball_color].publish(self.ball_candidate)
                    self.colors_found.add(self.ball_color)
                    self.ball_candidate = None
                    return
                else:
                    # rotate toward center
                    angular_vel = -0.002 * error
                    self.move_ttbot(0.0, angular_vel)
                    return

            angular_vel = 0.5  # rad/s
            self.move_ttbot(0.0, angular_vel)
            

            # Accumulate rotation
            if self.last_yaw is not None:
                delta_yaw = self.ryaw - self.last_yaw
                # Handle wrap-around
                if delta_yaw > np.pi:
                    delta_yaw -= 2 * np.pi
                elif delta_yaw < -np.pi:
                    delta_yaw += 2 * np.pi
                self.rotation_accum += delta_yaw
            
            self.last_yaw = self.ryaw
            
            # Check if full rotation completed
            if abs(self.rotation_accum) >= 2 * np.pi:
                self.move_ttbot(0.0, 0.0)
                self.nav_state = "PLAN"
            return

        # ---------- APPROACH_BALL ----------
        # if self.nav_state == "APPROACH_BALL":
        #     if self.ball_candidate is None:
        #         self.nav_state = "PLAN"
        #         return

        #     # Convert ball position to grid
        #     ball_x = self.ball_candidate.point.x
        #     ball_y = self.ball_candidate.point.y
        #     robot_x = self.ttbot_pose.position.x
        #     robot_y = self.ttbot_pose.position.y
            
        #     # Calculate approach point 0.5m from ball towards robot
        #     dx = robot_x - ball_x
        #     dy = robot_y - ball_y
        #     heading = math.atan2(dy, dx)
        #     self.get_logger().info(f"heading {heading}")   
        #     approach_x = robot_x + 0.5 * math.cos(heading)
        #     approach_y = robot_y + 0.5 * math.sin(heading)
            
            
        #     bx, by = self.world_to_map(approach_x, approach_y)
        #     ri, rj = self.world_to_map(robot_x, robot_y)
        #     start = (ri, rj)
        #     goal = (bx, by)

        #     path = self.astar(self.nav_map, start, goal)
        #     self.publish_path(path)
        #     self.get_logger().info(f"Planning path to ball color {self.ball_color} by approach {approach_x, approach_y} at grid {ball_x, ball_y} from {robot_x, robot_y}")
        #     if path is None or len(path) < 2:
        #         self.get_logger().warn("Cannot reach ball, skipping")
        #         self.ball_candidate = None
        #         self.nav_state = "PLAN"
        #         return
            
        #     self.current_path = path
        #     self.nav_state = "ConFIRM_BALL"
        #     return
        # #Confirm Ball Position
        # if self.nav_state == "ConFIRM_BALL":
        #     v, w, done = self.follow_path(self.current_path)
        #     self.move_ttbot(v, w)

        #     if done:
        #         # Check distance to ball
        #         dx = self.ball_candidate.point.x - self.ttbot_pose.position.x
        #         dy = self.ball_candidate.point.y - self.ttbot_pose.position.y
        #         dist = math.sqrt(dx*dx + dy*dy)

        #         if dist < 1 and self.detected_points[self.ball_color]:  # close enough to confirm
        #             self.get_logger().info(f"Confirmed {self.ball_color} ball")
        #             self.ball_publishers[self.ball_color].publish(self.ball_candidate)
        #             self.colors_found.add(self.ball_color)
        #             self.ball_candidate = None
        #             self.ball_color = None
        #             self.current_path = None
        #             self.nav_state = "PLAN"
        #             return

                
        #         self.nav_state = "APPROACH_BALL"
            
        #     return








def main(args=None):
    rclpy.init(args=args)

    task3 = Task3()

    try:
        rclpy.spin(task3)
    except KeyboardInterrupt:
        pass
    finally:
        task3.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
