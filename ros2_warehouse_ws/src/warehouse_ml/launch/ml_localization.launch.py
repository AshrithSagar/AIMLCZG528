"""
W2: the localizer with a grid of candidates, sized by the ML model.

    ros2 launch warehouse_ml ml_localization.launch.py              # grid:=ml  the model picks 3x3 / 5x5 / 7x7 per scan
    ros2 launch warehouse_ml ml_localization.launch.py grid:=3      # always 3x3: cheap, slow to recover from a slip
    ros2 launch warehouse_ml ml_localization.launch.py grid:=7      # always 7x7: recovers fast, 5x the work

The simulator's odometry drifts, and sometimes slips (slip_rate per second, slip_size metres).
"""

from launch import LaunchContext, LaunchDescription
from launch.action import Action
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from warehouse_lab.launch_tools import WarehouseLaunch


class MlLocalizationLaunch:
    """The localizer, the patrol and (for grid:=ml) the recommender, decided once the arguments are known."""

    @staticmethod
    def nodes(context: LaunchContext) -> list[Action]:
        grid = LaunchConfiguration("grid").perform(context)
        sim_time = LaunchConfiguration("sim").perform(context) == "gazebo"
        fixed_size = 3 if grid == "ml" else int(grid)  # with ML, 3x3 until the first recommendation arrives
        nodes: list[Action] = [
            Node(
                package="warehouse_lab",
                executable="localizer_node",
                output="screen",
                parameters=[
                    {
                        "candidates": "grid",
                        "grid_size": fixed_size,
                        "wait_for_grid_size": grid == "ml",
                        "use_sim_time": sim_time,
                    }
                ],
            ),
            Node(
                package="warehouse_lab",
                executable="patrol_node",
                output="screen",
                parameters=[{"laps": 3, "use_sim_time": sim_time}],
            ),
        ]
        if grid == "ml":
            nodes.append(
                Node(
                    package="warehouse_ml",
                    executable="grid_recommender_node",
                    output="screen",
                    parameters=[{"use_sim_time": sim_time}],
                )
            )
        return nodes


def generate_launch_description() -> LaunchDescription:
    args = [
        DeclareLaunchArgument("grid", default_value="ml", choices=["ml", "3", "5", "7"]),
        DeclareLaunchArgument("odom_noise", default_value="0.1"),
        DeclareLaunchArgument("slip_rate", default_value="0.3"),
        DeclareLaunchArgument("slip_size", default_value="0.5"),
    ]
    sim = {
        "odom_noise": LaunchConfiguration("odom_noise"),
        "odom_turn_bias": 0.05,
        "slip_rate": LaunchConfiguration("slip_rate"),
        "slip_size": LaunchConfiguration("slip_size"),
        "num_beams": 9,
        "fov_deg": 270.0,
    }
    ld = WarehouseLaunch(sim).build([], args)
    ld.add_action(OpaqueFunction(function=MlLocalizationLaunch.nodes))
    return ld
