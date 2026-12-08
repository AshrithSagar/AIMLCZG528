"""
Just the robot: its URDF in RViz, with sliders for the wheel joints.

    ros2 launch warehouse_description display.launch.py
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("warehouse_description"))
    description = ParameterValue(
        Command(["xacro ", str(share / "urdf" / "warehouse_bot.urdf.xacro")]),
        value_type=str,
    )
    return LaunchDescription(
        [
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[{"robot_description": description}],
            ),
            Node(
                package="joint_state_publisher_gui",
                executable="joint_state_publisher_gui",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", str(share / "rviz" / "display.rviz")],
            ),
        ]
    )
