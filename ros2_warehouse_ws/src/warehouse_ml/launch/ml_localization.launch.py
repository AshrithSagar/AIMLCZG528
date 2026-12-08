"""
W2: the localizer with a grid of candidates, sized by the ML model.

    ros2 launch warehouse_ml ml_localization.launch.py              # grid:=ml  the model picks 3x3 / 7x7 / 11x11 per scan
    ros2 launch warehouse_ml ml_localization.launch.py grid:=3      # always 3x3: cheap, slow to recover from a slip
    ros2 launch warehouse_ml ml_localization.launch.py grid:=11     # always 11x11: recovers fast, 13x the work
    ros2 launch warehouse_ml ml_localization.launch.py model_path:=$HOME/grid_model.joblib   # your own model file

The simulator's odometry drifts, and sometimes slips (slip_rate per second, slip_size metres).
Both side by side, same slips: compare_localization.launch.py.
"""

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from warehouse_ml.launch_tools import SlipSimulation, W2Nodes


class MlLocalizationLaunch:
    @staticmethod
    def nodes(context: LaunchContext, sim_time: bool) -> list[Node]:
        grid = LaunchConfiguration("grid").perform(context)
        ml = grid == "ml"
        nodes = [
            W2Nodes.localizer(
                sim_time, grid_size=3 if ml else int(grid), ml=ml
            ),  # ML: 3x3 until the first size
            W2Nodes.patrol(sim_time),
        ]
        return (
            [
                *nodes,
                W2Nodes.recommender(sim_time, W2Nodes.str_arg(context, "model_path")),
            ]
            if ml
            else nodes
        )


def generate_launch_description() -> LaunchDescription:
    grid = DeclareLaunchArgument(
        "grid", default_value="ml", choices=["ml", "3", "5", "7", "9", "11"]
    )
    return SlipSimulation.launch([grid], MlLocalizationLaunch.nodes)
