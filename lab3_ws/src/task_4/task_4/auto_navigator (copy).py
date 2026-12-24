#!/usr/bin/env python3
from ament_index_python.packages import get_package_share_directory
import os


import sys
import os
import numpy as np

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Pose, Twist
from std_msgs.msg import Float32

from PIL import Image, ImageOps

import matplotlib.pyplot as plt
import matplotlib.cm as cm


import yaml
import pandas as pd

from copy import copy, deepcopy
import time


class Map():
    def __init__(self, map_name, package_name='task_4'):
        # Get absolute path to your package's share directory
        pkg_share = get_package_share_directory(package_name)
        map_path = os.path.join(pkg_share, 'maps', map_name + '.yaml')

        self.map_im, self.map_df, self.limits = self.__open_map(map_path)
        self.image_array = self.__get_obstacle_map(self.map_im, self.map_df)

    def __repr__(self):
        fig, ax = plt.subplots(dpi=150)
        ax.imshow(self.image_array,extent=self.limits, cmap=cm.gray)
        ax.plot()
        return ""

    def __open_map(self,map_yaml_path):
        # Open the YAML file which contains the map name and other
        # configuration parameters
        f = open(map_yaml_path, 'r')
        map_df = pd.json_normalize(yaml.safe_load(f))
        # Open the map image
        image_filename = map_df.image[0]
        image_path = os.path.join(os.path.dirname(map_yaml_path), image_filename)
        im = Image.open(image_path)
        size = 200, 200
        im.thumbnail(size)
        im = ImageOps.grayscale(im)
        # Get the limits of the map. This will help to display the map
        # with the correct axis ticks.
        xmin = map_df.origin[0][0]
        xmax = map_df.origin[0][0] + im.size[0] * map_df.resolution[0]
        ymin = map_df.origin[0][1]
        ymax = map_df.origin[0][1] + im.size[1] * map_df.resolution[0]

        return im, map_df, [xmin,xmax,ymin,ymax]

    def __get_obstacle_map(self,map_im, map_df):
        img_array = np.reshape(list(self.map_im.getdata()),(self.map_im.size[1],self.map_im.size[0]))
        up_thresh = self.map_df.occupied_thresh[0]*255
        low_thresh = self.map_df.free_thresh[0]*255

        for j in range(self.map_im.size[0]):
            for i in range(self.map_im.size[1]):
                if img_array[i,j] > up_thresh:
                    img_array[i,j] = 255
                else:
                    img_array[i,j] = 0
        return img_array




class MapProcessor():
    def __init__(self,map_name, package_name='task_4'):
        self.map = Map(map_name, package_name)
        self.inf_map_img_array = np.zeros(self.map.image_array.shape)
        self.map_graph = Tree(map_name)

    def __modify_map_pixel(self,map_array,i,j,value,absolute):
        if( (i >= 0) and
            (i < map_array.shape[0]) and
            (j >= 0) and
            (j < map_array.shape[1]) ):
            if absolute:
                map_array[i][j] = value
            else:
                map_array[i][j] += value

    def __inflate_obstacle(self,kernel,map_array,i,j,absolute):
        dx = int(kernel.shape[0]//2)
        dy = int(kernel.shape[1]//2)
        if (dx == 0) and (dy == 0):
            self.__modify_map_pixel(map_array,i,j,kernel[0][0],absolute)
        else:
            for k in range(i-dx,i+dx):
                for l in range(j-dy,j+dy):
                    self.__modify_map_pixel(map_array,k,l,kernel[k-i+dx][l-j+dy],absolute)

    def inflate_map(self,kernel,absolute=True):
        # Perform an operation like dilation, such that the small wall found during the mapping process
        # are increased in size, thus forcing a safer path.
        self.inf_map_img_array = np.zeros(self.map.image_array.shape)
        for i in range(self.map.image_array.shape[0]):
            for j in range(self.map.image_array.shape[1]):
                if self.map.image_array[i][j] == 0:
                    self.__inflate_obstacle(kernel,self.inf_map_img_array,i,j,absolute)
        r = np.max(self.inf_map_img_array)-np.min(self.inf_map_img_array)
        if r == 0:
            r = 1
        self.inf_map_img_array = (self.inf_map_img_array - np.min(self.inf_map_img_array))/r

    def get_graph_from_map(self):
        # Create the nodes that will be part of the graph, considering only valid nodes or the free space
        for i in range(self.map.image_array.shape[0]):
            for j in range(self.map.image_array.shape[1]):
                if self.inf_map_img_array[i][j] == 0:
                    nodeT = NodeT('%d,%d'%(i,j))
                    self.map_graph.add_node(nodeT)
        # Connect the nodes through edges
        for i in range(self.map.image_array.shape[0]):
            for j in range(self.map.image_array.shape[1]):
                if self.inf_map_img_array[i][j] == 0:
                    if (i > 0):
                        if self.inf_map_img_array[i-1][j] == 0:
                            # add an edge up
                            child_up = self.map_graph.g['%d,%d'%(i-1,j)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_up],[1])
                    if (i < (self.map.image_array.shape[0] - 1)):
                        if self.inf_map_img_array[i+1][j] == 0:
                            # add an edge down
                            child_dw = self.map_graph.g['%d,%d'%(i+1,j)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_dw],[1])
                    if (j > 0):
                        if self.inf_map_img_array[i][j-1] == 0:
                            # add an edge to the left
                            child_lf = self.map_graph.g['%d,%d'%(i,j-1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_lf],[1])
                    if (j < (self.map.image_array.shape[1] - 1)):
                        if self.inf_map_img_array[i][j+1] == 0:
                            # add an edge to the right
                            child_rg = self.map_graph.g['%d,%d'%(i,j+1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_rg],[1])
                    if ((i > 0) and (j > 0)):
                        if self.inf_map_img_array[i-1][j-1] == 0:
                            # add an edge up-left
                            child_up_lf = self.map_graph.g['%d,%d'%(i-1,j-1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_up_lf],[np.sqrt(2)])
                    if ((i > 0) and (j < (self.map.image_array.shape[1] - 1))):
                        if self.inf_map_img_array[i-1][j+1] == 0:
                            # add an edge up-right
                            child_up_rg = self.map_graph.g['%d,%d'%(i-1,j+1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_up_rg],[np.sqrt(2)])
                    if ((i < (self.map.image_array.shape[0] - 1)) and (j > 0)):
                        if self.inf_map_img_array[i+1][j-1] == 0:
                            # add an edge down-left
                            child_dw_lf = self.map_graph.g['%d,%d'%(i+1,j-1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_dw_lf],[np.sqrt(2)])
                    if ((i < (self.map.image_array.shape[0] - 1)) and (j < (self.map.image_array.shape[1] - 1))):
                        if self.inf_map_img_array[i+1][j+1] == 0:
                            # add an edge down-right
                            child_dw_rg = self.map_graph.g['%d,%d'%(i+1,j+1)]
                            self.map_graph.g['%d,%d'%(i,j)].add_children([child_dw_rg],[np.sqrt(2)])

    def gaussian_kernel(self, size, sigma=1):
        size = int(size) // 2
        x, y = np.mgrid[-size:size+1, -size:size+1]
        normal = 1 / (2.0 * np.pi * sigma**2)
        g =  np.exp(-((x**2 + y**2) / (2.0*sigma**2))) * normal
        r = np.max(g)-np.min(g)
        sm = (g - np.min(g))*1/r
        return sm

    def rect_kernel(self, size, value):
        m = np.ones(shape=(size,size))
        return m

    def draw_path(self,path):
        path_tuple_list = []
        path_array = copy(self.inf_map_img_array)
        for pose_stamped in path.poses:
            x = pose_stamped.pose.position.x
            y = pose_stamped.pose.position.y
            tup = tuple(map(int, idx.split(',')))
            path_tuple_list.append(tup)
            path_array[tup] = 0.5
        return path_array

class Queue():
    def __init__(self, init_queue = []):
        self.queue = copy(init_queue)
        self.start = 0
        self.end = len(self.queue)-1

    def __len__(self):
        numel = len(self.queue)
        return numel

    def __repr__(self):
        q = self.queue
        tmpstr = ""
        for i in range(len(self.queue)):
            flag = False
            if(i == self.start):
                tmpstr += "<"
                flag = True
            if(i == self.end):
                tmpstr += ">"
                flag = True

            if(flag):
                tmpstr += '| ' + str(q[i]) + '|\n'
            else:
                tmpstr += ' | ' + str(q[i]) + '|\n'

        return tmpstr

    def __call__(self):
        return self.queue

    def initialize_queue(self,init_queue = []):
        self.queue = copy(init_queue)

    def sort(self,key=str.lower):
        self.queue = sorted(self.queue,key=key)

    def push(self,data):
        self.queue.append(data)
        self.end += 1

    def pop(self):
        p = self.queue.pop(self.start)
        self.end = len(self.queue)-1
        return p

class NodeT():
    def __init__(self,name):
        self.name = name
        self.children = []
        self.weight = []

    def __repr__(self):
        return self.name

    def add_children(self,nodeT,w=None):
        if w == None:
            w = [1]*len(nodeT)
        self.children.extend(nodeT)
        self.weight.extend(w)

class Tree():
    def __init__(self,name):
        self.name = name
        self.root = 0
        self.end = 0
        self.g = {}
     
    def add_node(self, nodeT, start = False, end = False):
        self.g[nodeT.name] = nodeT
        if(start):
            self.root = nodeT.name
        elif(end):
            self.end = nodeT.name

    def set_as_root(self,nodeT):
        # These are exclusive conditions
        self.root = True
        self.end = False

    def set_as_end(self,nodeT):
        # These are exclusive conditions
        self.root = False
        self.end = True


class AStar():
    def __init__(self,in_tree):
        self.in_tree = in_tree
        self.q = Queue()
        self.dist = {name:np.inf for name,nodeT in in_tree.g.items()}
        self.h = {name:0 for name,nodeT in in_tree.g.items()}
        self.via = {name:0 for name,nodeT in in_tree.g.items()}

        # for name,nodeT in in_tree.g.items():
        #     start = tuple(map(int, name.split(',')))
        #     end = tuple(map(int, self.in_tree.end.split(',')))
        #     self.h[name] = np.sqrt((end[0]-start[0])**2 + (end[1]-start[1])**2)

        
        # for __,nodeT in in_tree.g.items():
        #     self.q.push(nodeT)

    def __get_f_score(self,nodeT):
        #pass
        # Place code here (remove the pass
        # statement once you start coding)
        return self.dist[nodeT.name] + self.h[nodeT.name]

    def solve(self, sn, en):
        # #pass
        # # Place code here (remove the pass
        # # statement once you start coding)
        # self.dist[sn.name] = 0
        # while len(self.q) > 0:
        #     # sort by f-score instead of g
        #     self.q.sort(key=self.__get_f_score)
        #     u = self.q.pop()

        #     if u.name == en.name:
        #         break

        #     for i in range(len(u.children)):
        #         c = u.children[i]
        #         w = u.weight[i]
        #         new_dist = self.dist[u.name] + w
        #         if new_dist < self.dist[c.name]:
        #             self.dist[c.name] = new_dist
        #             self.via[c.name] = u.name
        # Reset values for this search
        self.q = list(self.in_tree.g.values())
        self.dist = {name: np.inf for name in self.in_tree.g}
        self.via = {name: None for name in self.in_tree.g}

        start_name = sn.name
        end_name = en.name

        # Compute heuristic dynamically now that we know the goal
        for name in self.in_tree.g:
            sx, sy = map(int, name.split(','))
            ex, ey = map(int, end_name.split(','))
            self.h[name] = np.sqrt((ex - sx)**2 + (ey - sy)**2)

        # Initialize
        self.dist[start_name] = 0

        # A* main loop
        while len(self.q) > 0:
            # sort by f = g + h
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

    def reconstruct_path(self,sn,en):
        # path = []
        # dist = 0
        # # Place code here
        # start_key = sn.name
        # end_key = en.name
        # dist = self.dist[end_key]
        # u = end_key
        # path = [u]
        # while u != start_key:
        #     u = self.via[u]
        #     if u is None:   # No path found
        #         return [], np.inf
        #     path.append(u)
        # path.reverse()
        # return path,dist
        start_key = sn.name
        end_key = en.name
        dist = self.dist[end_key]
        u = end_key
        path = [u]

        while u != start_key:
            u = self.via[u]
            if u is None:
                return [], np.inf
            path.append(u)

        path.reverse()
        return path, dist

class Navigation(Node):
    """! Navigation node class.
    This class should serve as a template to implement the path planning and
    path follower components to move the turtlebot from position A to B.
    """

    def __init__(self, node_name='Navigation'):
        """! Class constructor.
        @param  None.
        @return An instance of the Navigation class.
        """
        super().__init__(node_name)
        # Path planner/follower related variables
        self.path = Path()
        self.goal_pose = PoseStamped()
        self.ttbot_pose = PoseStamped()
        self.start_time = 0.0

        # Subscribers
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.__goal_pose_cbk, 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.__ttbot_pose_cbk, 10)

        # Publishers
        self.path_pub = self.create_publisher(Path, 'global_plan', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.calc_time_pub = self.create_publisher(Float32, 'astar_time',10) #DO NOT MODIFY

        # Node rate
        self.rate = self.create_rate(10)

        # Initialize Map and Graph
        self.get_logger().info("Initializing map and graph...")
        self.map_processor = MapProcessor('sync_classroom_map', package_name='task_4')
        self.map_processor.inflate_map(self.map_processor.rect_kernel(5, 1))
        self.map_processor.get_graph_from_map()

        # Store the graph (Tree object)
        self.tree = self.map_processor.map_graph
        self.get_logger().info("Map graph successfully built.")


    def __goal_pose_cbk(self, data):
        """! Callback to catch the goal pose.
        @param  data    PoseStamped object from RVIZ.
        @return None.
        """
        self.goal_pose = data
        self.get_logger().info(
            'goal_pose: {:.4f}, {:.4f}'.format(self.goal_pose.pose.position.x, self.goal_pose.pose.position.y))

    def __ttbot_pose_cbk(self, data):
        """! Callback to catch the position of the vehicle.
        @param  data    PoseWithCovarianceStamped object from amcl.
        @return None.
        """
        self.ttbot_pose = data.pose
        self.get_logger().info(
            'ttbot_pose: {:.4f}, {:.4f}'.format(self.ttbot_pose.pose.position.x, self.ttbot_pose.pose.position.y))

    def a_star_path_planner(self, start_pose, end_pose):
        """! A Start path planner.
        @param  start_pose    PoseStamped object containing the start of the path to be created.
        @param  end_pose      PoseStamped object containing the end of the path to be created.
        @return path          Path object containing the sequence of waypoints of the created path.
        """
        path = Path()
        self.get_logger().info(
            'A* planner.\n> start: {},\n> end: {}'.format(start_pose.pose.position, end_pose.pose.position))
        self.start_time = self.get_clock().now().nanoseconds*1e-9 #Do not edit this line (required for autograder)
        # TODO: IMPLEMENTATION OF THE A* ALGORITHM
        # path.poses.append(start_pose)
        # path.poses.append(end_pose)

        #get graph nodes
        start_x = round(start_pose.pose.position.x)
        start_y = round(start_pose.pose.position.y)
        end_x = round(end_pose.pose.position.x)
        end_y = round(end_pose.pose.position.y)

        start_name = f"{start_x},{start_y}"
        end_name = f"{end_x},{end_y}"

        astar = AStar(self.tree)

        sn = self.tree.g[start_name]
        en = self.tree.g[end_name]
        astar.solve(sn, en)

        #Reconstruct path
        node_path, total_dist = astar.reconstruct_path(sn, en)
        if total_dist == float("inf"):
            self.get_logger().warn("No path found!")
            return path
        
        #Convert node path to PoseStamped
        for node_name in node_path:
            x_str, y_str = node_name.split(',')
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = float(x_str)
            pose.pose.position.y = float(y_str)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        
        # Do not edit below (required for autograder)
        self.astarTime = Float32()
        self.astarTime.data = float(self.get_clock().now().nanoseconds*1e-9-self.start_time)
        self.calc_time_pub.publish(self.astarTime)
        
        return path

    def get_path_idx(self, path, vehicle_pose):
        """! Path follower.
        @param  path                  Path object containing the sequence of waypoints of the created path.
        @param  current_goal_pose     PoseStamped object containing the current vehicle position.
        @return idx                   Position in the path pointing to the next goal pose to follow.
        """
        idx = 0
        # TODO: IMPLEMENT A MECHANISM TO DECIDE WHICH POINT IN THE PATH TO FOLLOW idx <= len(path)
        return idx

    def path_follower(self, vehicle_pose, current_goal_pose):
        """! Path follower.
        @param  vehicle_pose           PoseStamped object containing the current vehicle pose.
        @param  current_goal_pose      PoseStamped object containing the current target from the created path. This is different from the global target.
        @return path                   Path object containing the sequence of waypoints of the created path.
        """
        speed = 0.0
        heading = 0.0
        # TODO: IMPLEMENT PATH FOLLOWER
        return speed, heading

    def move_ttbot(self, speed, heading):
        """! Function to move turtlebot passing directly a heading angle and the speed.
        @param  speed     Desired speed.
        @param  heading   Desired yaw angle.
        @return path      object containing the sequence of waypoints of the created path.
        """
        cmd_vel = Twist()
        # TODO: IMPLEMENT YOUR LOW-LEVEL CONTROLLER
        cmd_vel.linear.x = speed
        cmd_vel.angular.z = heading

        self.cmd_vel_pub.publish(cmd_vel)

    
    def is_same_pose(self, pose1, pose2, pos_tolerance=0.05):
        dx = pose1.pose.position.x - pose2.pose.position.x
        dy = pose1.pose.position.y - pose2.pose.position.y
        dz = pose1.pose.position.z - pose2.pose.position.z
        distance = (dx**2 + dy**2 + dz**2) ** 0.5
        return distance < pos_tolerance


    def run(self):
        """! Main loop of the node. You need to wait until a new pose is published, create a path and then
        drive the vehicle towards the final pose.
        @param none
        @return none
        """
        prev_start = None
        prev_goal = None

        while rclpy.ok():
            # Call the spin_once to handle callbacks
            rclpy.spin_once(self, timeout_sec=0.1)  # Process callbacks without blocking
            
            if self.ttbot_pose is None or self.goal_pose is None:
                continue  # Skip until both are set
            # 1. Create the path to follow
            if (prev_start is None or prev_goal is None or not self.is_same_pose(self.ttbot_pose, prev_start) or not self.is_same_pose(self.goal_pose, prev_goal)):
                path = self.a_star_path_planner(self.ttbot_pose, self.goal_pose)
                path_arr = self.map_processor.draw_path(path)
                plt.imshow(path_arr, cmap='gray')
                plt.show()
            # # 2. Loop through the path and move the robot
            # idx = self.get_path_idx(path, self.ttbot_pose)
            # current_goal = path.poses[idx]
            # speed, heading = self.path_follower(self.ttbot_pose, current_goal)
            # self.move_ttbot(speed, heading)

            prev_start = self.ttbot_pose
            prev_goal = self.goal_pose

            # self.rate.sleep()
            # # Sleep for the rate to control loop timing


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
