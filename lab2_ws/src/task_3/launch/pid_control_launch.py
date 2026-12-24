#launch file
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='task_3',
            #namespace='pid_controller',
            executable='pid_speed_controller',
            name='pid_speed_controller'
        ),
    ])
