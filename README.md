# ME 597: Learning Autonomous Systems with ROS 2

Coursework and project portfolio for Purdue's ME 597 course, *Learning Autonomous Systems with ROS 2* (Fall 2025). The course builds from ROS 2 fundamentals through robot control, navigation, and perception, then applies those skills in a final autonomous-robot project.

The [official course-materials repository](https://github.com/naslab-projects/ME597-Fall2025) contains the complete course and assignment instructions. The summaries below describe the assignments represented in this repository; consult the linked instructions for full requirements.

## Labs and project

| Course unit | Assignment focus | Work in this repository |
| --- | --- | --- |
| [Lab 1: ROS 2 basics](https://github.com/naslab-projects/ME597-Fall2025/blob/main/1-ROS_2_Basics/1-Lab_1_instructions.md) | Build ROS 2 publisher/subscriber nodes and launch files; create custom message and service interfaces; record topic data with rosbag. | [`lab1_ws/`](./lab1_ws/) |
| [Lab 2: kinematics and control](https://github.com/naslab-projects/ME597-Fall2025/blob/main/2-Kinematics_%26_Control/1-Lab_2_instructions.md) | Implement a PID controller using forward-facing LiDAR data to stop the robot 0.35 m from an obstacle; publish velocity commands. The lab also includes physical-robot control and an inverse-kinematics exercise. | [`lab2_ws/`](./lab2_ws/) |
| [Lab 3: autonomous navigation](https://github.com/naslab-projects/ME597-Fall2025/blob/main/3-Navigation/1-Lab_3_instructions.md) | Create maps, implement A* path planning and a path follower, then test autonomous navigation in simulation and on hardware. The assignment prohibits using Nav2 for the student-written navigation logic. | [`lab3_ws/`](./lab3_ws/) |
| [Lab 4: perception](https://github.com/naslab-projects/ME597-Fall2025/blob/main/4-Perception/1-Lab_4_instructions.md) | **Task 5:** publish recorded video frames, detect the red triangle, report its centroid and dimensions, publish a `BoundingBox2D`, and show an overlay. **Task 6:** use camera perception and control to track a red ball. | [`lab4_ws/`](./lab4_ws/) |
| [Final project: TurtleBot3 simulation](https://github.com/naslab-projects/ME597-Fall2025/blob/main/5-Final_Project/1-Turtlebot_Instructions.md) | Autonomously map an environment, navigate around static obstacles, and search for and localize colored balls. | [`Final_project/`](./Final_project/) |

The course materials also include a separate [VRX final-project option](https://github.com/naslab-projects/ME597-Fall2025/blob/main/5-Final_Project/2-Final_VRX_Instructions.md). This repository's final-project work is the TurtleBot3 Gazebo version.

## Final project implementation highlights

The project implements exploration and path planning in custom ROS 2 nodes, while reusing SLAM Toolbox for mapping and AMCL/map server for localization.

### Task 1 — Autonomous mapping

- **Demo:** [Watch the 3× final-implementation demo](./videos/compressed/final-project-task1-autonomous-mapping-final-3x.mp4); the [full-length final recording](./videos/compressed/final-project-task1-autonomous-mapping.mp4) is also available.
- **Method:** The [`task1.py`](./Final_project/src/turtlebot3_gazebo/src/lab4/task1.py) node receives SLAM occupancy updates and inflates obstacles for safe route planning. It constructs a free/unknown/occupied visualization, extracts map-edge candidates with Canny, removes points too close to obstacles using a distance transform, and separates the remaining frontiers into front, left, right, and rear sectors relative to the robot. Sector centroids become candidate goals, snapped to nearby frontier points when needed; the nearest centroid is selected and a custom eight-neighbor A* planner builds the route. The node republishes frontier/goal markers and follows A* waypoints with heading and curvature-based velocity control. When the map or goal changes, it recalculates the path and removes reached goals, continuing until no frontier sectors remain.

### Task 2 — Navigation around static obstacles

- **Demo:** [Watch the 3× Gazebo RRT* demonstration](./videos/compressed/final-project-task2-rrt-star-3x.mp4); the [full-length recording](./videos/compressed/final-project-task2-rrt-star.mp4) is also available.
- **Method:** The [`task2_bonus.py`](./Final_project/src/turtlebot3_gazebo/src/lab4/task2_bonus.py) implementation demonstrated in this video uses RRT* on an inflated occupancy grid. It samples free-space goals and random map cells, extends the tree toward each sample, chooses the lowest-cost feasible parent, rewires neighboring nodes, and connects a path when the tree reaches the goal. It consumes live LiDAR updates to mark obstacles, checks upcoming path segments, and regenerates the RRT* route when a local route becomes unsafe. The bonus launch option is selected with `static_obstacles:=true bonus:=true`.
- **Development history:** [Earlier A* implementation (3×)](./videos/compressed/final-project-task2-a-star-early-3x.mp4); [original recording](./videos/compressed/final-project-task2-a-star-early.mp4).

### Task 3 — Colored-ball search and localization

- **Demo:** [Watch the final Gazebo autonomous-search demo](./videos/compressed/final-project-task3-colored-ball-search.mp4).
- **Method:** The node loads the known classroom occupancy map and generates candidate viewpoints from regularly spaced and random free-map cells. It ray-casts from each candidate to estimate visible cells, greedily selects viewpoints that maximize newly visible coverage, and displays the combined coverage in the opening visualization. During execution, a state machine follows A* paths to those viewpoints, stops and rotates to scan, updates obstacles from live LiDAR, and replans unsafe routes. Red, green, and blue balls are isolated with HSV masks and contour filtering; range is estimated from apparent size and known diameter, detections are transformed into the map frame, and `/red_pos`, `/green_pos`, and `/blue_pos` publish `PointStamped` positions.

## Lab video demonstrations

### Lab 3 — Autonomous navigation in simulation

- **Demo:** [Watch the Lab 3 simulation demo](./videos/compressed/lab3-autonomous-navigation-simulation.mp4). The video shows the free-space node map, a selected RViz goal, the planned A* route, and the TurtleBot following the route.
- **Method:** The [`auto_navigator.py`](./lab3_ws/src/task_4/task_4/auto_navigator.py) node loads the simulation map, inflates obstacles to account for the robot radius, and identifies robot-sized free cells as graph nodes. It receives the robot pose from AMCL and a goal pose from RViz, connects adjacent free nodes, and uses a custom Euclidean-heuristic A* search to build a path. A pure-pursuit-style waypoint follower publishes `/robot/cmd_vel` commands; after planning, the node asks for confirmation before following the path and stops within 0.15 m of the final goal.

Lab 3 hardware demonstration: [Watch the TurtleBot 4 hardware autonomous-navigation demo](./videos/compressed/lab3-hardware-navigation.mp4). The robot localizes against the provided classroom map. After setting its initial pose in RViz, the operator selects a goal pose there; the custom A* planner and path follower then navigate the robot toward it

### Lab 4, Task 5 — Red-triangle detection

- **Demo:** [Watch the live video-processing demo](./videos/compressed/lab4-task5-red-triangle-detection.mp4). It shows the red triangle with a bounding box overlaid.
- **Method:** The publisher replays `lab4_video.avi`. The detector thresholds red in HSV, cleans the mask, extracts contours, and bounds the largest contour. It publishes the bounding-box center and dimensions as a `vision_msgs/BoundingBox2D` on `/bbox`.

### Lab 4, Task 6 — Red-ball tracking in Gazebo

- **Demo:** [Watch the Gazebo tracking demo](./videos/compressed/lab4-task6-red-ball-tracking.mp4). It shows the robot centering on and maintaining distance from a red ball, alongside the live and filtered camera feeds and the simulator.
- **Method:** The tracker thresholds red in HSV, cleans the mask, and finds the ball centroid from the largest contour. PID feedback uses horizontal image error to steer and vertical image position as a distance proxy for forward/backward motion; the robot stops when the ball is not detected.

## Repository layout

```text
.
├── lab1_ws/       # Lab 1: ROS 2 basics
├── lab2_ws/       # Lab 2: PID distance control
├── lab3_ws/       # Lab 3: mapping and autonomous navigation
├── lab4_ws/       # Lab 4: vision detection and ball tracking
├── Final_project/ # TurtleBot3 Gazebo final project
├── bag_files/     # Recorded ROS data
├── package/       # Legacy duplicate; see note below
└── videos/
    └── compressed/ # Compressed MP4 demos
```

The workspaces are kept separate because each may have different packages and dependencies. `lab4_ws/src/vision_opencv` and parts of the simulation workspaces contain upstream ROS packages; see their licenses and documentation for attribution and usage terms.

## Building a workspace

Install ROS 2 and the dependencies required by the workspace you want to use. The course simulation instructions target ROS 2 Humble; individual packages may require additional ROS packages or Python libraries.

Build one workspace at a time from its own directory:

```bash
source /opt/ros/humble/setup.bash
cd lab3_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

Replace `lab3_ws` with `lab2_ws` or `lab4_ws` as appropriate. Final-project simulator launch examples are in the [TurtleBot3 Gazebo README](./Final_project/src/turtlebot3_gazebo/README.md). Launch files and package-specific instructions are located alongside each ROS 2 package.

Lab 1 packages are directly under `lab1_ws/` rather than a `src/` subdirectory; when installing dependencies there, use `rosdep install --from-paths . --ignore-src -r -y`.

## Notes

- This repository contains independent course assignments, not one application. Check each package's `package.xml`, launch files, and README for its exact dependencies and run instructions.
- `lab1_ws/` is the canonical location for Lab 1. The legacy `package/` directory duplicates its `task_1`, `task_2`, and `task_2_interfaces` packages and also contains a `sim_utils` copy that is already in `Final_project/`; it is redundant.
- The MP4 demos in `videos/compressed/` are the versions intended for sharing and tracking; original WebM recordings remain ignored.
- ROS bags, videos, and simulation assets are included where available; availability may depend on the branch and files committed.
