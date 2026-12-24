#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory

import numpy as np
if not hasattr(np, 'float'):
    np.float = float
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from std_msgs.msg import Float32

from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import yaml
import pandas as pd

from copy import copy
import math
from tf_transformations import euler_from_quaternion


class Map():
    def __init__(self, map_name, package_name='task_4'):
        # Get absolute path to your package's share directory
        pkg_share = get_package_share_directory(package_name)
        map_yaml_path = os.path.join(pkg_share, 'maps', map_name + '.yaml')

        # Load YAML and image (full resolution — do NOT thumbnail)
        self.map_im, self.map_df, self.limits = self.__open_map(map_yaml_path)

        # store resolution and origin for conversions
        self.resolution = float(self.map_df.resolution[0])
        # origin in yaml is [origin_x, origin_y, yaw]
        self.origin = (float(self.map_df.origin[0][0]), float(self.map_df.origin[0][1]))

        # create binary obstacle image at native resolution
        self.image_array = self.__get_obstacle_map(self.map_im, self.map_df)

    def __repr__(self):
        fig, ax = plt.subplots(dpi=150)
        ax.imshow(self.image_array, extent=self.limits, cmap=cm.gray)
        ax.plot()
        return ""

    def __open_map(self, map_yaml_path):
        # Open the YAML file and read map metadata
        with open(map_yaml_path, 'r') as f:
            map_df = pd.json_normalize(yaml.safe_load(f))

        # Resolve image path relative to YAML file and open full-resolution image
        image_filename = map_df.image[0]
        image_path = os.path.join(os.path.dirname(map_yaml_path), image_filename)
        im = Image.open(image_path)           # DO NOT thumbnail or resample
        im = ImageOps.grayscale(im)           # grayscale for easier processing

        # NOTE: PIL size = (width, height)
        width, height = im.size

        # Compute world limits using the YAML origin & resolution (important for RViz match)
        origin_x = map_df.origin[0][0]
        origin_y = map_df.origin[0][1]
        resolution = map_df.resolution[0]

        xmin = origin_x
        xmax = origin_x + width * resolution
        ymin = origin_y
        ymax = origin_y + height * resolution

        return im, map_df, [xmin, xmax, ymin, ymax]

    def __get_obstacle_map(self, map_im, map_df):
        # Use the map_im argument (not self.map_im) — keep original size
        width, height = map_im.size
        # PIL stores pixels row-major as width*height linear list; reshape to (height, width)
        img_array = np.reshape(list(map_im.getdata()), (height, width))
        up_thresh = map_df.occupied_thresh[0] * 255
        low_thresh = map_df.free_thresh[0] * 255

        # Build two candidate binary occupancy maps:
        #  - assume_black_occupied: occupied if pixel <= low_thresh (black pixels)
        #  - assume_white_occupied: occupied if pixel >= up_thresh (white pixels)
        out_black = np.zeros_like(img_array, dtype=np.uint8)
        out_white = np.zeros_like(img_array, dtype=np.uint8)

        for j in range(width):
            for i in range(height):
                val = img_array[i, j]
                if val <= low_thresh:
                    out_black[i, j] = 255
                else:
                    out_black[i, j] = 0

                if val >= up_thresh:
                    out_white[i, j] = 255
                else:
                    out_white[i, j] = 0

        # Heuristic: choose the map where occupied fraction is reasonable (not nearly 100%).
        frac_black = float(np.count_nonzero(out_black) / out_black.size)
        frac_white = float(np.count_nonzero(out_white) / out_white.size)

        # Prefer the candidate with smaller occupied fraction but not too small.
        # Typical maps have < 50% occupancy; pick the lower fraction unless it is extremely tiny.
        if 0.0005 < frac_black < 0.6 and frac_black <= frac_white:
            out = out_black
        elif 0.0005 < frac_white < 0.6 and frac_white < frac_black:
            out = out_white
        else:
            # fallback: use black-occupied interpretation if ambiguous
            out = out_black

        return out



class NodeT():
    def __init__(self, name):
        self.name = name
        # children: list of NodeT objects
        self.children = []
        # weights: list of numbers, same length as children
        self.weight = []

    def __repr__(self):
        return self.name

    def add_children(self, node_list, w=None):
        if w is None:
            w = [1] * len(node_list)
        self.children.extend(node_list)
        self.weight.extend(w)


class Tree():
    def __init__(self, name):
        self.name = name
        self.root = None  # name string of root node
        self.end = None   # name string of end node (optional)
        self.g = {}       # dict: name -> NodeT

    def add_node(self, nodeT, start=False, end=False):
        self.g[nodeT.name] = nodeT
        if start:
            self.root = nodeT.name
        if end:
            self.end = nodeT.name

    def set_as_root(self, node_name):
        self.root = node_name

    def set_as_end(self, node_name):
        self.end = node_name

    def get_closest_node(self, x_grid, y_grid):
        """
        Return the NodeT object in the graph whose integer grid coords are closest to (x_grid, y_grid).
        Input coords should be integer grid indices.
        """
        best = None
        best_dist = float('inf')
        for name, node in self.g.items():
            sx, sy = map(int, name.split(','))
            d = (sx - x_grid) ** 2 + (sy - y_grid) ** 2
            if d < best_dist:
                best_dist = d
                best = node
        return best
    
class MapProcessor():
    """Process a Map: inflate obstacles, build a graph of free cells, and helpers.
    robot-size-based inflation
      - self.map.image_array: 0 = free, 255 = occupied (matches Map.__get_obstacle_map)
      - self.inf_map_img_array: float in [0,1], 0 == free, >0 == obstacle influence
    """
    def __init__(self, map_name, package_name=None, robot_radius_m=0.06, kernel_type='rect'):
        # Load map
        if package_name is not None:
            self.map = Map(map_name, package_name)
        else:
            self.map = Map(map_name)

        self.height, self.width = self.map.image_array.shape
        self.resolution = self.map.resolution
        self.origin = self.map.origin

        # init structures
        self.inf_map_img_array = np.zeros((self.height, self.width), dtype=float)
        self.map_graph = Tree(map_name)

        # build an inflation kernel based on robot radius
        self.robot_radius_m = robot_radius_m
        robot_radius_px = max(0, int(math.ceil(self.robot_radius_m / self.resolution)))
        kernel_size = 2 * robot_radius_px + 1
        #print (kernel_size)
        if kernel_size <= 0:
            kernel_size = 1

        if kernel_type == 'gauss':
            self.kernel = self.gaussian_kernel(kernel_size, sigma=max(0.5, robot_radius_px / 2 if robot_radius_px>0 else 1.0))
        else:
            self.kernel = self.rect_kernel(kernel_size, value=1.0)

        # Inflate map and build graph
        self.inflate_map(self.kernel, absolute=True)
        # graph not built automatically to allow caller to tune params; caller can call get_graph_from_map()

    # ------------------ helper kernels ------------------
    def rect_kernel(self, size, value=1.0):
        return np.ones((size, size), dtype=float) * value

    def gaussian_kernel(self, size, sigma=1.0):
        k = size // 2
        x, y = np.mgrid[-k:k + 1, -k:k + 1]
        normal = 1 / (2.0 * np.pi * sigma ** 2)
        g = np.exp(-((x ** 2 + y ** 2) / (2.0 * sigma ** 2))) * normal
        # normalize to [0,1]
        g_min = np.min(g)
        g_max = np.max(g)
        if g_max - g_min == 0:
            return np.ones_like(g)
        return (g - g_min) / (g_max - g_min)

    # ------------------ low-level helpers ------------------
    def __modify_map_pixel(self, map_array, i, j, value, absolute):
        if (0 <= i < map_array.shape[0]) and (0 <= j < map_array.shape[1]):
            if absolute:
                map_array[i][j] = value
            else:
                map_array[i][j] += value

    def __inflate_obstacle(self, kernel, map_array, i, j, absolute):
        dx = kernel.shape[0] // 2
        dy = kernel.shape[1] // 2
        for k in range(i - dx, i + dx + 1):
            for l in range(j - dy, j + dy + 1):
                kk = k - i + dx
                ll = l - j + dy
                if 0 <= kk < kernel.shape[0] and 0 <= ll < kernel.shape[1]:
                    self.__modify_map_pixel(map_array, k, l, kernel[kk][ll], absolute)

    # ------------------ inflation ------------------
    def inflate_map(self, kernel, absolute=True):
        """Inflate obstacles using kernel. Map image convention: 255 = occupied."""
        rows, cols = self.map.image_array.shape
        self.inf_map_img_array = np.zeros((rows, cols), dtype=float)

        # iterate OCCUPIED pixels (value 255) and add kernel around them
        for i in range(rows):
            for j in range(cols):
                if self.map.image_array[i, j] == 255:
                    self.__inflate_obstacle(kernel, self.inf_map_img_array, i, j, absolute)

        # normalize to [0,1]
        r = np.max(self.inf_map_img_array) - np.min(self.inf_map_img_array)
        if r == 0:
            r = 1.0
        self.inf_map_img_array = (self.inf_map_img_array - np.min(self.inf_map_img_array)) / r

    # ------------------ graph building ------------------
    def get_graph_from_map(self, fit_to_robot=False, grid_stride=None):
        """Build graph nodes and connect neighbors.

        Args:
          fit_to_robot: if True, place square nodes spaced by robot diameter and only
                        where the robot-sized square neighborhood is free in inf_map.
          grid_stride: optional integer stride (in pixels) between candidate nodes.
                       If None and fit_to_robot=True, stride = robot diameter in pixels.
        """
        rows, cols = self.map.image_array.shape

        # reset graph
        self.map_graph = Tree(self.map.name if hasattr(self.map, 'name') else 'map_graph')

        # compute robot size in pixels
        robot_radius_px = max(0, int(math.ceil(self.robot_radius_m / self.resolution)))
        robot_diam_px = max(1, 2 * robot_radius_px + 1)

        if fit_to_robot:
            # choose stride (use robot diameter if not provided)
            stride = grid_stride if (grid_stride is not None and grid_stride >= 1) else robot_diam_px

            nodes_added = {}
            i_start = robot_radius_px
            j_start = robot_radius_px
            i_end = rows - robot_radius_px
            j_end = cols - robot_radius_px

            # iterate candidate centers with the chosen stride
            for i in range(i_start, i_end, stride):
                for j in range(j_start, j_end, stride):
                    # check square footprint around (i,j) of half-size robot_radius_px
                    i0 = i - robot_radius_px
                    i1 = i + robot_radius_px
                    j0 = j - robot_radius_px
                    j1 = j + robot_radius_px
                    # ensure bounds
                    if i0 < 0 or j0 < 0 or i1 >= rows or j1 >= cols:
                        continue
                    # if any inflated value > 0 (occupied influence) then not safe
                    patch = self.inf_map_img_array[i0:i1 + 1, j0:j1 + 1]
                    if np.any(patch > 0.0):
                        continue
                    name = f"{i},{j}"
                    node = NodeT(name)
                    self.map_graph.add_node(node)
                    nodes_added[(i, j)] = node

            # connect neighbors on the coarse grid (8-connected)
            offsets = [(-stride, 0), (stride, 0), (0, -stride), (0, stride),
                       (-stride, -stride), (-stride, stride), (stride, -stride), (stride, stride)]
            for (i, j), node in nodes_added.items():
                for di, dj in offsets:
                    ni = i + di
                    nj = j + dj
                    neighbor = nodes_added.get((ni, nj))
                    if neighbor is not None:
                        cost = math.hypot(di, dj) * self.resolution  # convert pixels -> meters
                        node.add_children([neighbor], [cost])

        else:
            # dense graph: node per free pixel (inf_map == 0)
            for i in range(rows):
                for j in range(cols):
                    if self.inf_map_img_array[i][j] == 0:
                        node = NodeT(f"{i},{j}")
                        self.map_graph.add_node(node)

            # connect 8-connected neighbors; convert pixel costs to meters
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]
            for i in range(rows):
                for j in range(cols):
                    if self.inf_map_img_array[i][j] == 0:
                        node = self.map_graph.g.get(f"{i},{j}")
                        if node is None:
                            continue
                        for di, dj in offsets:
                            ni = i + di
                            nj = j + dj
                            if 0 <= ni < rows and 0 <= nj < cols and self.inf_map_img_array[ni][nj] == 0:
                                child = self.map_graph.g.get(f"{ni},{nj}")
                                if child is not None:
                                    meter_cost = math.hypot(di, dj) * self.resolution
                                    node.add_children([child], [meter_cost])

    # ------------------ conversions ------------------
    def world_to_map(self, wx, wy):
        # j = column index, i = row index
        j = int(round((wx - self.map.origin[0]) / self.map.resolution))
        i = int(round((wy - self.map.origin[1]) / self.map.resolution))
        # flip y because image row 0 is top, world y increases upward
        i = self.map.image_array.shape[0] - i - 1
        return i, j

    def map_to_world(self, i, j):
        # i = row, j = col
        wx = j * self.map.resolution + self.map.origin[0]
        # flip back
        wy = (self.map.image_array.shape[0] - i - 1) * self.map.resolution + self.map.origin[1]
        return wx, wy

    # ------------------ visualization ------------------
    def draw_path(self, path):
        """Return a copy of inflated map with path points marked as 0.5.

        Accepts nav_msgs/Path, list of "i,j" strings, or list of (i,j) tuples.
        """
        path_points = []

        # ROS Path message
        if hasattr(path, "poses"):
            for pose_stamped in path.poses:
                xw = pose_stamped.pose.position.x
                yw = pose_stamped.pose.position.y
                gx = int(round((xw - self.map.origin[0]) / self.map.resolution))
                gy = int(round((yw - self.map.origin[1]) / self.map.resolution))
                gy = self.map.image_array.shape[0] - gy - 1
                path_points.append((gy, gx))

        elif isinstance(path, (list, tuple)) and len(path) > 0 and isinstance(path[0], str):
            for idx in path:
                tup = tuple(map(int, idx.split(',')))
                path_points.append(tup)

        elif isinstance(path, (list, tuple)) and len(path) > 0 and isinstance(path[0], (tuple, list)):
            for tup in path:
                path_points.append((int(tup[0]), int(tup[1])))

        else:
            return copy(self.inf_map_img_array)

        path_array = copy(self.inf_map_img_array)
        for (i, j) in path_points:
            if 0 <= i < path_array.shape[0] and 0 <= j < path_array.shape[1]:
                path_array[i, j] = 0.5

        return path_array
    def plot_node_map(self, save_path=None, csv_path=None, show=True, overlay_inflated=True,
                  node_color='red', marker='s', markersize=4, figsize=(8,6)):
        """
        Visualize node centers on the map.

        Args:
        save_path: optional path to save a PNG image (e.g., 'nodes.png').
        csv_path: optional path to save node list CSV (cols: i,j,x,y).
        show: whether to call plt.show().
        overlay_inflated: if True show inflated map (self.inf_map_img_array), else raw map image.
        """
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=figsize, dpi=120)

        # Choose background image (inflated values in [0,1] or raw occupancy [0/255])
        if overlay_inflated and hasattr(self, 'inf_map_img_array'):
            img = self.inf_map_img_array
            cmap = 'gray'
        else:
            img = self.map.image_array
            cmap = 'gray'

        # extent should match Map.limits (xmin, xmax, ymin, ymax)
        try:
            extent = self.map.limits
        except Exception:
            # fallback: image extent from origin/resolution
            extent = [self.map.origin[0],
                    self.map.origin[0] + self.map.image_array.shape[1] * self.map.resolution,
                    self.map.origin[1],
                    self.map.origin[1] + self.map.image_array.shape[0] * self.map.resolution]

        ax.imshow(img, cmap=cmap, extent=extent, origin='upper')
        xs, ys = [], []
        for name in self.map_graph.g:
            i, j = map(int, name.split(','))
            xw, yw = self.map_to_world(i, j)
            xs.append(xw)
            ys.append(yw)
        ax.scatter(xs, ys, c=node_color, s=markersize, marker=marker, alpha=0.9)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_title('Graph node centers ({} nodes)'.format(len(xs)))

        if csv_path:
            import csv
            with open(csv_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['i', 'j', 'x_m', 'y_m'])
                for name in self.map_graph.g:
                    i, j = map(int, name.split(','))
                    xw, yw = self.map_to_world(i, j)
                    w.writerow([i, j, xw, yw])

        if save_path:
            fig.savefig(save_path, bbox_inches='tight', dpi=150)

        if show:
            plt.show()
        plt.close(fig)



class AStar():
    def __init__(self, in_tree, resolution=1.0):
        self.in_tree = in_tree
        # meters per pixel (used to convert grid index differences into meters)
        self.resolution = float(resolution)
        # these are initialized per-search in solve()
        self.dist = {}
        self.h = {}
        self.via = {}
        self.q = []

    def __get_f_score(self, node):
        return self.dist[node.name] + self.h[node.name]

    def solve(self, sn, en):
        """Run A* from start node (NodeT) to end node (NodeT)."""
        self.q = list(self.in_tree.g.values())
        self.dist = {name: float('inf') for name in self.in_tree.g}
        self.via = {name: None for name in self.in_tree.g}
        self.h = {name: 0.0 for name in self.in_tree.g}

        start_name = sn.name
        end_name = en.name

        # Compute heuristic (euclidean distance to goal in meters)
        ex, ey = map(int, end_name.split(','))
        for name in self.in_tree.g:
            sx, sy = map(int, name.split(','))
            dx = (ex - sx) * self.resolution
            dy = (ey - sy) * self.resolution
            self.h[name] = math.hypot(dx, dy)

        self.dist[start_name] = 0.0

        # Main loop: pick node with smallest f = g + h
        while len(self.q) > 0:
            # sort descending so pop() returns the node with smallest f-score
            self.q.sort(key=self.__get_f_score, reverse=True)
            u = self.q.pop()

            if u.name == end_name:
                break

            for i in range(len(u.children)):
                c = u.children[i]
                w = u.weight[i]
                new_dist = self.dist[u.name] + w
                if new_dist < self.dist[c.name]:
                    self.dist[c.name] = new_dist
                    self.via[c.name] = u.name

    def reconstruct_path(self, sn, en):
        start_key = sn.name
        end_key = en.name
        if end_key not in self.dist or self.dist[end_key] == float('inf'):
            return [], float('inf')

        dist = self.dist[end_key]
        u = end_key
        path = [u]
        while u != start_key:
            u = self.via[u]
            if u is None:
                return [], float('inf')
            path.append(u)
        path.reverse()
        return path, dist


class Navigation(Node):
    def __init__(self, node_name='Navigation'):
        super().__init__(node_name)

        self.debug_flip_heading = True  # set True if spinning persists

        # state
        self.path = Path()
        self.goal_pose = None
        self.ttbot_pose = None
        self.have_goal = False
        self.have_pose = False
        self.start_time = 0.0

        # Subscribers
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.__goal_pose_cbk, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.__ttbot_pose_cbk, 10)

        # Publishers
        self.path_pub = self.create_publisher(Path, 'global_plan', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.calc_time_pub = self.create_publisher(Float32, 'astar_time', 10)  # DO NOT MODIFY

        # Node rate
        self.rate = self.create_rate(10)

        # Initialize map and graph
        self.get_logger().info("Initializing map and graph...")
        # map name should correspond to <package>/maps/<name>.yaml (without .yaml)
        self.map_processor = MapProcessor('sync_classroom_map', package_name='task_4')
        # small local inflate (constructor already inflated)
        # self.map_processor.inflate_map(self.map_processor.robot_radius_m)
        # build a robot-fit coarse graph (nodes spaced by robot diameter)
        self.map_processor.get_graph_from_map(fit_to_robot=True, grid_stride=None)
        self.tree = self.map_processor.map_graph
        self.get_logger().info("Map graph successfully built.")
        # show on screen (blocking) and save an image
        self.map_processor.plot_node_map(show=True)

        # arrival tolerance (meters) used to stop at final path point
        self.arrive_tolerance = 0.15

    def world_to_grid(self, x_world, y_world):
        """Use MapProcessor.world_to_map (which already handles flip/origin/resolution)."""
        return self.map_processor.world_to_map(x_world, y_world)

    def grid_to_world(self, i, j):
        """Use MapProcessor.map_to_world (which handles flip/origin/resolution)."""
        return self.map_processor.map_to_world(i, j)


    # Callbacks
    def __goal_pose_cbk(self, msg: PoseStamped):
        self.goal_pose = msg
        self.have_goal = True
        self.get_logger().info('goal_pose: {:.2f}, {:.2f}'.format(
            self.goal_pose.pose.position.x, self.goal_pose.pose.position.y))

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
        self.have_pose = True
        self.get_logger().info('ttbot_pose: {:.2f}, {:.2f}'.format(
            self.ttbot_pose.position.x, self.ttbot_pose.position.y))

    # Planner
    def a_star_path_planner(self, start_pose: PoseStamped, end_pose: PoseStamped) -> Path:
        path_msg = Path()
        self.get_logger().info('A* planner.\n> start: {},\n> end: {}'.format(
            start_pose.position if hasattr(start_pose, "position") else start_pose.pose.position,
            end_pose.position if hasattr(end_pose, "position") else end_pose.pose.position
        ))

        # required autograder timing
        self.start_time = self.get_clock().now().nanoseconds * 1e-9

        # convert world Pose -> grid indices
        # start_pose may be Pose (from amcl) or PoseStamped
        if hasattr(start_pose, "pose"):
            sp = start_pose.pose
        else:
            sp = start_pose
        if hasattr(end_pose, "pose"):
            ep = end_pose.pose
        else:
            ep = end_pose

        si, sj = self.world_to_grid(sp.position.x, sp.position.y)
        ei, ej = self.world_to_grid(ep.position.x, ep.position.y)

        # ensure nodes exist or pick closest valid nodes
        start_name = f"{si},{sj}"
        end_name = f"{ei},{ej}"

        if start_name in self.tree.g:
            sn = self.tree.g[start_name]
        else:
            self.get_logger().warn("Start node not found in graph, selecting closest.")
            sn = self.tree.get_closest_node(si, sj)
            if sn is None:
                self.get_logger().error("No start node available on map.")
                return path_msg

        if end_name in self.tree.g:
            en = self.tree.g[end_name]
        else:
            self.get_logger().warn("End node not found in graph, selecting closest.")
            en = self.tree.get_closest_node(ei, ej)
            if en is None:
                self.get_logger().error("No end node available on map.")
                return path_msg

        astar = AStar(self.tree, resolution=self.map_processor.resolution)
        astar.solve(sn, en)
        node_path, total_dist = astar.reconstruct_path(sn, en)
        
        

        if total_dist == float('inf') or len(node_path) == 0:
            self.get_logger().warn("No path found!")
            # publish zero timing anyway
            self.astarTime = Float32()
            self.astarTime.data = float(self.get_clock().now().nanoseconds * 1e-9 - self.start_time)
            self.calc_time_pub.publish(self.astarTime)
            return path_msg

        # convert node list "i,j" -> PoseStamped in world coordinates
        path_msg.header.frame_id = "map"
        for node_name in node_path:
            ni, nj = map(int, node_name.split(','))
            xw, yw = self.grid_to_world(ni, nj)
            ps = PoseStamped()
            ps.header.frame_id = "map"
            ps.pose.position.x = xw
            ps.pose.position.y = yw
            ps.pose.position.z = 0.0
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)

        # finish timing publish
        self.astarTime = Float32()
        self.astarTime.data = float(self.get_clock().now().nanoseconds * 1e-9 - self.start_time)
        self.calc_time_pub.publish(self.astarTime)

        # publish the path for visualization
        self.path_pub.publish(path_msg)

        return path_msg


    def is_same_pose(self, pose1, pose2, pos_tolerance=0.3):
        dx = pose1.position.x - pose2.position.x
        dy = pose1.position.y - pose2.position.y
        dz = getattr(pose1.position, 'z', 0.0) - getattr(pose2.position, 'z', 0.0)
        distance = math.hypot(dx, dy)
        return distance < pos_tolerance
    
    def get_yaw_from_pose(self, pose):
        q = pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        return yaw

    def get_path_idx(self, path, vehicle_pose, lookahead_dist=0.2):
        """
        Find the index of the path point ahead of the vehicle by a given distance.
        Returns the last path index if none are that far ahead.
        """
        if not path.poses:
            return 0

        # compute vehicle yaw
        yaw = self.get_yaw_from_pose(vehicle_pose) 

        # transform path points into vehicle frame and find first forward point beyond lookahead
        for idx, ps in enumerate(path.poses):
            dx = ps.pose.position.x - vehicle_pose.position.x
            dy = ps.pose.position.y - vehicle_pose.position.y
            # rotate by -yaw to vehicle frame
            x_r = math.cos(yaw) * dx + math.sin(yaw) * dy
            y_r = -math.sin(yaw) * dx + math.cos(yaw) * dy
            dist = math.hypot(x_r, y_r)
            
            # prefer points in front (x_r > 0) that are beyond lookahead
            if x_r > 0 and dist >= lookahead_dist:
                #print(f"Path idx {idx}: x_r={x_r:.2f}, y_r={y_r:.2f}, dist={dist:.2f}")
                return idx

        # fallback: choose the closest point ahead if any, otherwise last point
        closest_idx = None
        closest_dist = float('inf')
        for idx, ps in enumerate(path.poses):
            dx = ps.pose.position.x - vehicle_pose.position.x
            dy = ps.pose.position.y - vehicle_pose.position.y
            dist = math.hypot(dx, dy)
            #print(f"Path idx {idx}: dist={dist:.2f}")
            if dist < closest_dist:
                closest_dist = dist
                closest_idx = idx

        return closest_idx if closest_idx is not None else len(path.poses) - 1



    def path_follower(self, vehicle_pose, current_goal_pose):
        # Pure-pursuit style follower using a lookahead target in robot frame.
        # transform goal into robot frame
        yaw = self.get_yaw_from_pose(vehicle_pose) 
        dx = current_goal_pose.pose.position.x - vehicle_pose.position.x
        dy = current_goal_pose.pose.position.y - vehicle_pose.position.y
        x_r = math.cos(yaw) * dx + math.sin(yaw) * dy
        y_r = -math.sin(yaw) * dx + math.cos(yaw) * dy

        # distance to target
        dist = math.hypot(x_r, y_r)

        # Controller gains and limits
        Kp_lin = 0.6      # forward speed gain (higher for quicker response)
        Kp_ang = 0.7      # angular gain
        max_lin = 0.1
        max_ang = 1.0

        # desired heading in robot frame
        heading_error = math.atan2(y_r, x_r)
        # normalize
        #heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))
        
        # print(f"Robot frame: x_r={x_r:.2f}, y_r={y_r:.2f}")
        # print(f"yaw ={yaw:.2f}")
        # print(f"Heading error: {heading_error:.2f} rad")
        if abs(heading_error) > 1.0:  # ~114 degrees
            small_rev = -0.06  # m/s (slow reverse)
            ang = math.copysign(min(0.8 * max_ang, Kp_ang * abs(heading_error)), heading_error)
            return max(-max_lin, min(max_lin, small_rev)), ang

        # Curvature-based steering (pure-pursuit-like)
        lookahead = max(0.2, x_r)
        curvature = 0.0
        if lookahead > 0:
            curvature = 3.0 * y_r / (lookahead * lookahead)

        # forward/back speed selection using heading alignment
        forward_gain = math.cos(heading_error)
        if forward_gain >= 0.2:
            speed = Kp_lin * dist * forward_gain
        elif forward_gain >= 0.0:
            # small forward motion if roughly facing target
            speed = 0.08 * dist
        else:
            # allow slow reverse when target is behind (smaller gain)
            Kp_lin_back = 0.25 * Kp_lin
            speed = -Kp_lin_back * dist * min(1.0, abs(forward_gain))

        # clamp linear
        speed = max(-max_lin, min(max_lin, speed))

        # angular velocity from curvature and proportional heading term
        ang = speed * curvature + Kp_ang * heading_error

        # scale down angular when moving fast to avoid aggressive yawing
        speed_scale = min(1.0, abs(speed) / max_lin)
        ang *= (1.0 - 0.6 * speed_scale)

        # clamp angular
        ang = max(-max_ang, min(max_ang, ang))

        return speed, ang

    def move_ttbot(self, speed, heading):
        cmd_vel = Twist()
        cmd_vel.linear.x = speed
        cmd_vel.angular.z = heading
        self.cmd_vel_pub.publish(cmd_vel)

    # Main loop
    def run(self):
        prev_start = None
        prev_goal = None
        path = None
        self.enable_visualization = True
        self.enable_manual_prompt = True


        while rclpy.ok():
            #self.get_logger().info('part0 running...')
            rclpy.spin_once(self, timeout_sec=0.1)
            # wait until both poses have been received
            if not (self.have_pose and self.have_goal):
                continue
            #self.get_logger().info('part1 running...')    
            # choose Pose objects to pass in (amcl provided a Pose object)
            start_pose = self.ttbot_pose
            goal_pose = self.goal_pose
            
            # If changed start/goal compute new path
            if (prev_start is None or prev_goal is None or   #first itireation
                (((not self.is_same_pose(start_pose, prev_start)) or
                (not self.is_same_pose(goal_pose.pose, prev_goal))) and not path and not path.poses)):
                # a_star expects Pose or PoseStamped with .position; we pass Pose objects
                #self.get_logger().info('part2 running...')
                path = self.a_star_path_planner(start_pose, goal_pose)

                # visualize path array using MapProcessor.draw_path
                if self.enable_visualization:
                    #print("Here3")
                    path_arr = self.map_processor.draw_path(path)
                    #arr = self.map_processor.map.image_array
                    #print("Unique pixel values:", np.unique(arr)[:10])
                    plt.imshow(path_arr, cmap='gray')
                    plt.title('Inflated map with planned path (0.5 marked)')
                    plt.show()
                if self.enable_manual_prompt:
                    choice = input("\nPath planned successfully. Follow path? [y/N]: ").strip().lower()
                    if choice != "y":
                        print("Navigation cancelled by user.")
                        return

            # optional: follow path (stubs)
            if path and path.poses:
                # choose lookahead idx and current target
                idx = self.get_path_idx(path, start_pose)
                current_goal = path.poses[idx]
                #print(f"current goal is index {idx} at ({current_goal.pose.position.x:.2f}, {current_goal.pose.position.y:.2f})")

                # remove all waypoints already passed (before idx) so they aren't considered again
                             
                if idx > 0:
                    # delete earlier poses and republish trimmed path for visualization/consumers
                    del path.poses[:idx]
                    try:
                        self.path_pub.publish(path)
                    except Exception:
                        pass
                    # reset idx and current_goal to the new first element (if any)
                    idx = 0
                    if path.poses:
                        current_goal = path.poses[0]
                    else:
                        # path exhausted
                        current_goal = None


                # check distance to final path point; stop when reached
                last_goal = path.poses[-1]
                dx_last = last_goal.pose.position.x - start_pose.position.x
                dy_last = last_goal.pose.position.y - start_pose.position.y
                dist_to_last = math.hypot(dx_last, dy_last)
                if dist_to_last <= self.arrive_tolerance:
                    # reached final goal: stop and clear goal flag
                    self.move_ttbot(0.0, 0.0)
                    self.have_goal = False
                    self.get_logger().info("Reached final path point: stopping.")
                    # clear published path (optional)
                    self.path = Path()
                    self.path_pub.publish(self.path)
                else:
                    speed, heading = self.path_follower(start_pose, current_goal)
                    self.move_ttbot(speed, heading)

            prev_start = start_pose
            prev_goal = goal_pose.pose if hasattr(goal_pose, "pose") else goal_pose

            #self.rate.sleep()


# main
def main(args=None):
    rclpy.init(args=args)
    nav = Navigation(node_name='Navigation')
    try:
        nav.run()
    except KeyboardInterrupt:
        pass
    finally:
        nav.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
