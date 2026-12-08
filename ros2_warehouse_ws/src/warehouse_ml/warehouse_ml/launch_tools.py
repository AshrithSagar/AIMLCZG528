"""
What the W2 launch files share: the slipping simulator, and the localizer / recommender / patrol nodes.

    ml_localization.launch.py        one localizer: grid:=3 | 5 | 7 | ml
    compare_localization.launch.py   two localizers side by side, same robot, same slips: fixed grid vs ML
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from warehouse_lab.launch_tools import WarehouseLaunch


class SlipSimulation:
    """The W1 simulator, with odometry that drifts and now and then slips (slip_rate per second, slip_size m)."""

    ARGS = (
        DeclareLaunchArgument("odom_noise", default_value="0.1"),
        DeclareLaunchArgument("slip_rate", default_value="0.3"),
        DeclareLaunchArgument("slip_size", default_value="0.5"),
        DeclareLaunchArgument(
            "model_path",
            default_value="",
            description="model file from train_grid_model (empty: ~/.ros/warehouse_ml/grid_model.joblib)",
        ),
    )

    @staticmethod
    def params() -> dict[str, Any]:
        return {
            "odom_noise": LaunchConfiguration("odom_noise"),
            "odom_turn_bias": 0.05,
            "slip_rate": LaunchConfiguration("slip_rate"),
            "slip_size": LaunchConfiguration("slip_size"),
            "num_beams": 9,
            "fov_deg": 270.0,
        }

    @classmethod
    def launch(
        cls,
        extra_args: list[DeclareLaunchArgument],
        nodes: Callable[[LaunchContext, bool], list[Node]],
        rviz_config: Path | None = None,
    ) -> LaunchDescription:
        """The simulator, robot and RViz, plus `nodes(context, sim_time) -> [Node]` once the arguments are known."""
        ld = WarehouseLaunch(cls.params(), rviz_config).build(
            [], [*cls.ARGS, *extra_args]
        )
        ld.add_action(
            OpaqueFunction(
                function=lambda context: nodes(
                    context, LaunchConfiguration("sim").perform(context) == "gazebo"
                )
            )
        )
        return ld


class W2Nodes:
    """The nodes of W2, each optionally in a namespace (its topics then become /<namespace>/localizer/...)."""

    @staticmethod
    def localizer(
        sim_time: bool,
        grid_size: int,
        ml: bool,
        namespace: str | None = None,
        **extra: Any,
    ) -> Node:
        params = {
            "candidates": "grid",
            "grid_size": grid_size,
            "wait_for_grid_size": ml,
            "use_sim_time": sim_time,
        }
        return Node(
            package="warehouse_lab",
            executable="localizer_node",
            namespace=namespace,
            output="screen",
            parameters=[params | extra],
        )

    @staticmethod
    def recommender(
        sim_time: bool, model_path: str = "", namespace: str | None = None
    ) -> Node:
        """`model_path` empty: the node's default model file."""
        params: dict[str, Any] = {"use_sim_time": sim_time}
        if model_path:
            params["model_path"] = model_path
        return Node(
            package="warehouse_ml",
            executable="grid_recommender_node",
            namespace=namespace,
            output="screen",
            parameters=[params],
        )

    @staticmethod
    def patrol(sim_time: bool, laps: int = 3) -> Node:
        return Node(
            package="warehouse_lab",
            executable="patrol_node",
            output="screen",
            parameters=[{"laps": laps, "use_sim_time": sim_time}],
        )

    @staticmethod
    def rviz_config(name: str) -> Path:
        return Path(get_package_share_directory("warehouse_ml")) / "rviz" / name

    @staticmethod
    def int_arg(context: LaunchContext, name: str) -> int:
        """A launch argument's value as an int."""
        return int(LaunchConfiguration(name).perform(context))

    @staticmethod
    def str_arg(context: LaunchContext, name: str) -> str:
        """A launch argument's value as text."""
        return LaunchConfiguration(name).perform(context)
