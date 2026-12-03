"""
W1 part 1: the beam model at a known pose.

    ros2 launch warehouse_lab sensor_model.launch.py                  3 beams
    ros2 launch warehouse_lab sensor_model.launch.py num_beams:=9     more beams
    ros2 launch warehouse_lab sensor_model.launch.py sim:=gazebo      the same, in Gazebo

Drive it:  ros2 run teleop_twist_keyboard teleop_twist_keyboard
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

from warehouse_lab.launch_tools import WarehouseLaunch


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("num_beams", default_value="3"),
        DeclareLaunchArgument("fov_deg", default_value="90.0"),
        DeclareLaunchArgument("range_noise", default_value="0.05"),
    ]
    sim = {
        "num_beams": LaunchConfiguration("num_beams"),
        "fov_deg": LaunchConfiguration("fov_deg"),
        "range_noise": LaunchConfiguration("range_noise"),
    }
    return WarehouseLaunch(sim).build([("sensor_model_node", {})], args)
