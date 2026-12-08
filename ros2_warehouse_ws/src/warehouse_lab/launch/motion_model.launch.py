"""
W1 part 2a: a motion model on its own. The particle cloud spreads as the robot drives.

    ros2 launch warehouse_lab motion_model.launch.py                         velocity model, drive with teleop
    ros2 launch warehouse_lab motion_model.launch.py motion_model:=odometry  odometry model
    ros2 launch warehouse_lab motion_model.launch.py patrol:=true            the robot drives itself

Start again:  ros2 service call /motion_model/reset std_srvs/srv/Trigger
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from warehouse_lab.launch_tools import WarehouseLaunch


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument(
            "motion_model", default_value="velocity", choices=["velocity", "odometry"]
        ),
        DeclareLaunchArgument("noise_scale", default_value="1.0"),
        DeclareLaunchArgument("patrol", default_value="false"),
    ]
    ld = WarehouseLaunch().build(
        [
            (
                "motion_model_node",
                {
                    "motion_model": LaunchConfiguration("motion_model"),
                    "noise_scale": LaunchConfiguration("noise_scale"),
                },
            )
        ],
        args,
    )
    ld.add_action(
        Node(
            package="warehouse_lab",
            executable="patrol_node",
            output="screen",
            condition=IfCondition(LaunchConfiguration("patrol")),
        )
    )
    return ld
