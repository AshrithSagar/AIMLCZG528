"""
W1 part 2b: motion model + sensor model = localisation.

    ros2 launch warehouse_lab localization.launch.py                     perfect odometry
    ros2 launch warehouse_lab localization.launch.py odom_noise:=0.1     odometry drifts; the scans correct it
    ros2 launch warehouse_lab localization.launch.py patrol:=false       drive it yourself with teleop

Live:  ros2 param set /localizer_node correct false        (dead reckoning only)
       ros2 param set /simulator_node odom_turn_bias 0.05   (a systematic turning error)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from warehouse_lab.launch_tools import WarehouseLaunch


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("odom_noise", default_value="0.0"),
        DeclareLaunchArgument("odom_turn_bias", default_value="0.0"),
        DeclareLaunchArgument("num_beams", default_value="9"),
        DeclareLaunchArgument(
            "motion_model", default_value="odometry", choices=["velocity", "odometry"]
        ),
        DeclareLaunchArgument("num_candidates", default_value="3"),
        DeclareLaunchArgument("patrol", default_value="true"),
    ]
    sim = {
        "odom_noise": LaunchConfiguration("odom_noise"),
        "odom_turn_bias": LaunchConfiguration("odom_turn_bias"),
        "num_beams": LaunchConfiguration("num_beams"),
        "fov_deg": 270.0,
    }
    localizer = {
        "motion_model": LaunchConfiguration("motion_model"),
        "num_candidates": LaunchConfiguration("num_candidates"),
    }
    ld = WarehouseLaunch(sim).build([("localizer_node", localizer)], args)
    ld.add_action(
        Node(
            package="warehouse_lab",
            executable="patrol_node",
            output="screen",
            parameters=[{"laps": 2}],
            condition=IfCondition(LaunchConfiguration("patrol")),
        )
    )
    return ld
