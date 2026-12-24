#!/usr/bin/env python3

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist, Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener

import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import cv2
import math
import heapq


# Import other python packages that you think necessary


class Task1(Node):
    """
    Environment mapping task.
    """
    def __init__(self):
        super().__init__('task1_node')
        self.vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.marker_pub = self.create_publisher(MarkerArray, 'frontier_markers', 10)
        self.path_pub = self.create_publisher(Path, 'global_plan', 10)
        #self.create_subscription(LaserScan,'/scan',self.scan_cb,10)
        self.create_subscription(OccupancyGrid,'/map',self.grid_cb,10)
        self.timer = self.create_timer(0.1, self.timer_cb)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        #self.latest_scan = None    
        #self.have_scan = False 
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.have_pose = False
        self.nav_map = None
        self.old_map = None
        self.goal = None
        self.last_goal = None
        self.path = None
        self.map_has_changed = None
        self.skip_counter = None


    # def scan_cb(self, msg: LaserScan):
    #     self.latest_scan = msg
    #     self.have_scan = True


    def yaw_from_quaternion(self,q):
        """
        q = geometry_msgs/Quaternion
        """
        x, y, z, w = q.x, q.y, q.z, q.w

        # yaw (rotation around Z)
        siny_cosp = 2 * (w*z + x*y)
        cosy_cosp = 1 - 2 * (y*y + z*z)
        return math.atan2(siny_cosp, cosy_cosp)

    def timer_cb(self):
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return

        if self.nav_map is None:
            return
        
        rx = int((self.robot_x - self.origin.position.x) / self.resolution)
        ry = int((self.robot_y - self.origin.position.y) / self.resolution)
        start= (rx, ry)
        #self.get_logger().info(f"Robot pose: x={rx:.2f}, y={ry:.2f}")
       
        
        if self.goal is None and self.centroids:
            self.goal = min(self.centroids, key=lambda c: (c[0]-rx)**2 + (c[1]-ry)**2)
            #self.goal = self.centroids[0]
            self.last_goal = None

        if ((self.goal != self.last_goal and self.goal is not None) or self.map_has_changed) and self.centroids or len(self.path)<=2:
            self.map_has_changed = False
            #self.move_ttbot(0.0, 0.0)  # stop before planning
            #self.goal= self.centroids[0]
            self.goal = min(self.centroids, key=lambda c: (c[0]-rx)**2 + (c[1]-ry)**2)
            self.get_logger().info(f"New goal received : x={self.goal[0]:.2f}, y={self.goal[1]:.2f} ")
            self.path = self.astar(self.nav_map, start, self.goal)
            if not self.path:
                self.get_logger().warn(f"A* returned no path, goal is {self.goal}, position is {start}")
                # plt.figure(figsize=(12, 6))
                # plt.imshow(self.nav_map, cmap='jet', origin='lower')
                # plt.show()
                return
            self.publish_path(self.path)
            self.nav_done = False
            self.current_path_index = 0
            self.last_goal = self.goal
            
        if self.path and len(self.path)>2 and not self.nav_done:
            speed, ang, self.nav_done = self.follow_path(self.path)
            self.move_ttbot(speed, ang)
           #self.get_logger().info(f"Moving to goal speed={speed:.2f}, ang={ang:.2f}")
        else:
            if self.nav_done:
                if self.goal in self.centroids:
                    self.centroids.remove(self.goal)

                # Next goal
                if self.centroids:
                    self.goal = min(self.centroids, key=lambda c: (c[0]-rx)**2 + (c[1]-ry)**2)
                    #self.goal = self.centroids[0]
                    self.last_goal = None        # forces new A* planning
                    self.nav_done = False
                else:
                    self.skip_counter = 6
                    if self.front_pts:
                         self.move_ttbot(0.6, 0.0)
                         self.get_logger().info("forcing trough")
                    else:
                        self.move_ttbot(0.0, 0.4)
                    self.get_logger().info("Exploration finished.")
        # if self.same_map and self.goal_completed:
        #     self.move_ttbot(0.0, 0.5)
        #     self.get_logger().info("Rotating to update map...")
        #     return
    
    
    def get_robot_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(
                'map', 'base_link', rclpy.time.Time()
            )
            #self.get_logger().info('Transform found')
            self.robot_x = t.transform.translation.x
            self.robot_y = t.transform.translation.y
            self.robot_yaw = self.yaw_from_quaternion(t.transform.rotation)
            self.have_pose = True
            return True
        except Exception as e:
            self.have_pose = False
            self.get_logger().warn(f"TF pose not available: {e}")
            return False
        

    def classify_quadrant(self, fx, fy, rx, ry, yaw):
        # Global direction to frontier point
        angle_global = math.atan2(fy - ry, fx - rx)

        # Rotate into robot coordinate frame
        angle_robot = angle_global - yaw
        angle_robot = (angle_robot + math.pi) % (2*math.pi) - math.pi  # normalize [-pi, pi]
        ang_deg = math.degrees(angle_robot)

        # Quadrant classification
        if -20 <= ang_deg < 20:
            return "front"
        elif -80 <= ang_deg < -20:
            return "left"
        elif 20 <= ang_deg < 80:
            return "right"
        else:
            return "rear"
    


    """
    frontier Algorithm implementation
    """

    def grid_cb(self,msg):
        self.width  = msg.info.width
        self.height = msg.info.height
        self.resolution = msg.info.resolution
        self.origin = msg.info.origin
        self.get_logger().info(f"Map received: {self.width} x {self.height}")
        grid = np.array(msg.data).reshape((self.height, self.width))
        self.map_has_changed = False
        if np.array_equal(grid, self.old_map) and self.skip_counter < 5:
            self.get_logger().info(f"Skip.")
            self.skip_counter += 1
            return
        #if self.old_map is not None and  self.old_map.shape != (self.height, self.width):
        self.map_has_changed = True
        self.skip_counter = 0
        unknown   = (grid == -1)
        free      = (grid == 0)
        occupied  = (grid == 100)
        
        #clean_unknown = cv2.morphologyEx(unknown.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        thick_occ = cv2.dilate(occupied.astype(np.uint8), np.ones((3,3), np.uint8))
        self.nav_map = cv2.dilate(occupied.astype(np.uint8), np.ones((9,9), np.uint8))

        '''verify maps'''
        # plt.figure(figsize=(12, 6))
        # # First image
        # plt.subplot(1, 2, 1)
        # plt.imshow(grid, cmap='jet', origin='lower')
        # plt.axis('off')
        # # Second image
        # plt.subplot(1, 2, 2)
        # plt.imshow(self.nav_map, cmap='gray', origin='lower')
        # plt.axis('off')
        # plt.tight_layout()
        # plt.show()

        img = np.zeros((self.height, self.width), dtype=np.uint8)
        img[free]    = 0
        img[thick_occ ==1]= 255
        img[unknown == 1] = 127
        edges = cv2.Canny(img, 50, 150)

        ys, xs = np.where(edges > 0)
        edge_pixels = list(zip(xs, ys))

        
        

        # plt.figure(figsize=(12, 6))
        # # First image
        # plt.subplot(1, 2, 1)
        # plt.imshow(img, cmap='jet', origin='lower')
        # plt.axis('off')
        # # Second image
        # plt.subplot(1, 2, 2)
        # plt.imshow(edges, cmap='gray', origin='lower')
        # plt.axis('off')
        # plt.tight_layout()
        # plt.show()

        '''find frontiers by checking pixels and neighbors'''
        # frontiers = []
        # for y in range(1, self.height-1):
        #     for x in range(1, self.width-1):
        #         if clean_unknown[y][x] == 0:  # FREE
        #             # Check neighbors
        #             neighbors = [
        #                 grid[y+1][x], grid[y-1][x], grid[y][x+1], grid[y][x-1]
        #             ]
        #             if -1 in neighbors:   
        #                 frontiers.append((x, y))

        '''try to filter out next to wall'''
        self.filtered = []
        #filtered_image = np.zeros((self.height, width), dtype=np.uint8)
        dist_pix = cv2.distanceTransform((1 - thick_occ), cv2.DIST_L2, 5)
        # print("occupied unique:", np.unique(occupied.astype(np.uint8)))
        # print("dist min/max:", dist_pix.min(), dist_pix.max())
        for (x, y) in edge_pixels:
            if dist_pix[y, x] >= 1.2:
                self.filtered.append((x, y))
                #filtered_image[y, x] = 
        if not self.filtered:
            self.get_logger().info("No frontier points found after filtering.")
            return
        
        '''get robot pose'''
        robot_pose = self.get_robot_pose()
        if robot_pose is None:
            return
        rx = round((self.robot_x - self.origin.position.x) / self.resolution)
        ry = round((self.robot_y - self.origin.position.y) / self.resolution)
        yaw = self.robot_yaw

        '''group and find centroids relative to robot'''
        self.front_pts = []
        right_pts = []
        left_pts = []
        rear_pts = []
        #self.centroids = self.cluster_frontiers(self.filtered).values()
        #filtered_image = np.zeros((self.height, self.width), dtype=np.uint8)
        self.centroids = []
        for (fx, fy) in self.filtered:
            #if math.hypot(fx - rx, fy - ry) <= 20.0: 
                q = self.classify_quadrant(fx, fy, rx, ry, yaw)

                if q == "front":
                    self.front_pts.append((fx, fy))
                    #filtered_image[fy, fx] = 255
                elif q == "right":
                    right_pts.append((fx, fy))
                    #filtered_image[fy, fx] = 200
                elif q == "left":
                    left_pts.append((fx, fy))
                    #filtered_image[fy, fx] = 150
                else:
                    rear_pts.append((fx, fy))
                    #filtered_image[fy, fx] = 100
        # plt.figure(figsize=(12, 6))
        # plt.imshow(filtered_image, cmap='jet', origin='lower')
        # plt.show()

        self.centroids.extend ([
            self.cluster_centroid(pts)
            for pts in (self.front_pts, right_pts, left_pts, rear_pts)
            if pts and len(pts) >= 10
        ])

        # clusters = self.cluster_frontiers(self.filtered)
        # for cluster in clusters:
        #     cx, cy = self.cluster_centroid(cluster)
        #     self.centroids.append((cx, cy))

        #Check point is on nav grid
        #free_points = np.array(np.where(self.nav_map == 0)).T  # shape (N,2)
        tree = cKDTree(self.filtered)
        #tree_occ = cKDTree(np.array(np.where(self.nav_map == 0)).T)
        self.centroids = [self.snap_to_free_point(c, tree) for c in self.centroids]
        #self.centroids = [self.snap_to_free_point(c, tree_occ) for c in self.centroids]
        #print("Centroids:", centroids)
        self.publish_frontier_markers(self.filtered, self.centroids)

        # centroid in grid coords
        #self.goal = self.snap_goal_to_nearest_frontier(self.goal, filtered)
        #
        
        self.old_map = grid.copy()
        # path = self.astar(self.map, start, (66,35))
        # if path:
        #     self.publish_path(path)
        #     speed, ang, done = self.follow_path(path)
        #     self.move_ttbot(speed, ang)
        # else:
        #     self.get_logger().warn("No path found.")




    '''clustering frontier points with radius'''
    # def cluster_frontiers(self, frontier_points):
    #     visited = set()
    #     clusters = []

    #     for p in frontier_points:
    #         if p in visited:
    #             continue

    #         # Start BFS from this frontier
    #         queue = [p]
    #         cluster = []
    #         visited.add(p)

    #         while queue:
    #             cx, cy = queue.pop()
    #             cluster.append((cx, cy))

    #            # Check **all** frontier points within radius
    #         for nx, ny in frontier_points:
    #             if (nx, ny) not in visited:
    #                 dx = nx - cx
    #                 dy = ny - cy
    #                 if dx*dx + dy*dy <= 100:
    #                     visited.add((nx, ny))
    #                     queue.append((nx, ny))

    #         clusters.append(cluster)

    #     return clusters

    # def cluster_frontiers(self, points):

    #     pts = np.array(points)
    #     if len(pts) == 0:
    #         return {}

    #     db = DBSCAN(eps=2, min_samples=2).fit(pts)
    #     labels = db.labels_

    #     clusters = {}
    #     for pt, label in zip(pts, labels):
    #         if label == -1:
    #             continue
    #         clusters.setdefault(label, []).append(pt)

    #     return {
    #         cid: np.mean(np.array(pts), axis=0)
    #         for cid, pts in clusters.items()
    #     }

    
    def cluster_centroid(self,cluster):
        xs = [p[0] for p in cluster]
        ys = [p[1] for p in cluster]
        return (int(sum(xs)/len(xs)), int(sum(ys)/len(ys)))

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
            p.x = x * self.resolution + self.origin.position.x
            p.y = y * self.resolution + self.origin.position.y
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
            sphere.pose.position.x = cx * self.resolution + self.origin.position.x
            sphere.pose.position.y = cy * self.resolution + self.origin.position.y
            sphere.pose.position.z = 0.05

            markers.markers.append(sphere)

        self.marker_pub.publish(markers)

    def snap_to_free_point(self,point, tree):
        # point = (y, x)
        distance, idx = tree.query(point)  # find nearest free point
        nearest_point = tree.data[idx]
        return tuple(nearest_point)


    '''
    Path planning function(s)
    '''
    
    def astar(self, grid, start, goal):
        #self.get_logger().info(f"start grid = {start}, goal grid = {goal}")

        gx, gy = map(int, goal)
        rx, ry = map(int, start)
        #self.get_logger().info(f"start grid = {rx,ry}, goal grid = {gx,gy}")
        if grid[gy, gx] in (1, 100):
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

        if grid[ry, rx] in (1, 100):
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
                return path[::-1]

            cx, cy = current

            for dx, dy in neighbors:
                nx, ny = cx + dx, cy + dy

                if nx < 0 or ny < 0 or nx >= grid.shape[1] or ny >= grid.shape[0]:
                    continue

                if grid[ny, nx] in (1, 100):
                    continue

                step_cost = 1.414 if dx != 0 and dy != 0 else 1.0
                new_cost = cost + step_cost

                if (nx, ny) not in gscore or new_cost < gscore[(nx, ny)]:
                    gscore[(nx, ny)] = new_cost
                    heapq.heappush(open_set, (new_cost + h((nx, ny), goal), new_cost, (nx, ny)))
                    came_from[(nx, ny)] = current

        return None

    
    def grid_to_world(self, gx, gy):
        wx = gx * self.resolution + self.origin.position.x
        wy = gy * self.resolution + self.origin.position.y
        return wx, wy

   
    def follow_path(self, path, waypoint_threshold=0.1):
        if not path or len(path) == 0:
            self.get_logger().warn("No path to follow.")
            return None, None, True   # speed, ang, done

        if not hasattr(self, 'current_path_index'):
            self.current_path_index = 0

        if self.current_path_index >= len(path):
            #self.get_logger().info("Path completed.")
                return 0.0, 0.0, True

        # extract waypoint
        gx, gy = path[self.current_path_index]
        gx, gy = self.grid_to_world(gx, gy)
        # get robot pose
        ryaw = self.robot_yaw

        # distance to current waypoint
        dx = gx - self.robot_x
        dy = gy - self.robot_y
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
            x,y = self.grid_to_world(x, y)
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




def main(args=None):
    rclpy.init(args=args)

    task1 = Task1()

    try:
        rclpy.spin(task1)
    except KeyboardInterrupt:
        pass
    finally:
        task1.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()