from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='task_5',
            #namespace='pid_controller',
            executable='image_publisher',
        ),
        Node(
            package='task_5',
            #namespace='pid_controller',
            executable='object_detector',
        )
    ])