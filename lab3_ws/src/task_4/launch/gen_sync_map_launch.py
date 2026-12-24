#launch file
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # Get paths to the packages
    tb4_nav_dir = get_package_share_directory('turtlebot4_navigation')
    tb4_viz_dir = get_package_share_directory('turtlebot4_viz')

    # Point to their launch files
    nav_launch_file = os.path.join(tb4_nav_dir, 'launch', 'slam.launch.py')
    viz_launch_file = os.path.join(tb4_viz_dir, 'launch', 'view_robot.launch.py')

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav_launch_file)
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(viz_launch_file)
        ),
    ])
