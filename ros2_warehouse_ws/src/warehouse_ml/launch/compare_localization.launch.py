"""
W2: grid localisation without and with ML, side by side: one robot, the same scans, the same slips.

    ros2 launch warehouse_ml compare_localization.launch.py              # fixed 3x3 vs ML
    ros2 launch warehouse_ml compare_localization.launch.py fixed:=11    # fixed 11x11 vs ML: same accuracy, 10x the work
    ros2 launch warehouse_ml compare_localization.launch.py model_path:=$HOME/grid_model.joblib   # your own model

Two localizer_nodes, in two namespaces:
    /fixed/localizer/...   always the same grid size              red path
    /ml/localizer/...      the grid size from /ml/grid_size       blue path, coloured grid cells
                           (/ml/grid_recommender_node)
Green: the truth. The text under the robot: each one's error, grid size, and candidates per scan.
"""

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node
from warehouse_ml.launch_tools import SlipSimulation, W2Nodes


class CompareLocalizationLaunch:
    @staticmethod
    def nodes(context: LaunchContext, sim_time: bool) -> list[Node]:
        fixed = W2Nodes.int_arg(context, "fixed")
        return [
            W2Nodes.localizer(
                sim_time,
                fixed,
                ml=False,
                namespace="fixed",
                label=f"without ML ({fixed}x{fixed})",
                text_offset=-0.7,
                show_grid=False,  # one grid on screen is enough: the ML one
                show_top=0,
            ),
            W2Nodes.localizer(
                sim_time, 3, ml=True, namespace="ml", label="with ML", text_offset=-1.3
            ),
            W2Nodes.recommender(
                sim_time, W2Nodes.str_arg(context, "model_path"), namespace="ml"
            ),
            W2Nodes.patrol(sim_time),
        ]


def generate_launch_description() -> LaunchDescription:
    fixed = DeclareLaunchArgument(
        "fixed", default_value="3", choices=["3", "5", "7", "9", "11"]
    )
    return SlipSimulation.launch(
        [fixed], CompareLocalizationLaunch.nodes, W2Nodes.rviz_config("compare.rviz")
    )
