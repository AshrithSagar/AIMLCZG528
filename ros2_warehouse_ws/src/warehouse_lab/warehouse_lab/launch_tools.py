"""
What every launch file in this package starts, so each launch file only lists what is special about it.

    always:   robot model (robot_state_publisher), robot_tf_node, RViz
    sim:=kinematic   simulator_node (+ joint_state_publisher for the wheels)        default, no GPU needed
    sim:=gazebo      Gazebo with the same warehouse and robot, bridged to the same topics
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.action import Action
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from .gazebo_world import GazeboWorldWriter
from .models import WarehouseMap


class WarehouseLaunch:
    PKG, DESC = "warehouse_lab", "warehouse_description"

    def __init__(
        self, sim_params: dict[str, Any] | None = None, rviz_config: Path | None = None
    ) -> None:
        self.desc_share = Path(get_package_share_directory(self.DESC))
        self.lab_share = Path(get_package_share_directory(self.PKG))
        self.sim_params = sim_params or {}
        self.rviz_config = rviz_config or self.lab_share / "rviz" / "warehouse.rviz"

    def build(
        self,
        nodes: list[tuple[str, dict[str, Any]]],
        args: list[DeclareLaunchArgument] | None = None,
    ) -> LaunchDescription:
        """`nodes`: (executable, parameters) of the extra nodes. A parameter value that is a LaunchConfiguration
        is resolved when the launch runs."""
        common_args = [
            DeclareLaunchArgument(
                "sim",
                default_value="kinematic",
                choices=["kinematic", "gazebo"],
                description="kinematic: our light simulator; gazebo: Gazebo Harmonic",
            ),
            DeclareLaunchArgument("rviz", default_value="true"),
        ]
        return LaunchDescription(
            common_args
            + (args or [])
            + [OpaqueFunction(function=self._actions, kwargs={"nodes": nodes})]
        )

    def node(self, executable: str, params: dict[str, Any], sim_time: bool) -> Node:
        return Node(
            package=self.PKG,
            executable=executable,
            output="screen",
            parameters=[params | {"use_sim_time": sim_time}],
        )

    # ------------------------------------------------------------------------------------
    def _actions(
        self, context: LaunchContext, nodes: list[tuple[str, dict[str, Any]]]
    ) -> list[Action]:
        gazebo = LaunchConfiguration("sim").perform(context) == "gazebo"
        resolve = {k: self._value(v, context) for k, v in self.sim_params.items()}

        actions: list[Action] = [
            self._robot_description(gazebo),
            self.node("robot_tf_node", {}, gazebo),
            Node(
                package="rviz2",
                executable="rviz2",
                output="log",
                parameters=[{"use_sim_time": gazebo}],
                arguments=["-d", str(self.rviz_config)],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
        if gazebo:
            actions += self._gazebo()
        else:
            actions += [
                self.node("simulator_node", resolve, False),
                Node(
                    package="joint_state_publisher",
                    executable="joint_state_publisher",
                    output="log",
                ),
            ]
        for executable, params in nodes:
            actions.append(
                self.node(
                    executable,
                    {k: self._value(v, context) for k, v in params.items()},
                    gazebo,
                )
            )
        return actions

    @staticmethod
    def _value(v: Any, context: LaunchContext) -> Any:
        if not isinstance(v, LaunchConfiguration):
            return v
        text = v.perform(context)
        for cast in (int, float):
            try:
                return cast(text)
            except ValueError:
                pass
        return {"true": True, "false": False}.get(text.lower(), text)

    def _robot_description(self, gazebo: bool) -> Node:
        xacro_file = self.desc_share / "urdf" / "warehouse_bot.urdf.xacro"
        description = ParameterValue(
            Command(["xacro ", str(xacro_file), f" gazebo:={str(gazebo).lower()}"]),
            value_type=str,
        )
        return Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            output="log",
            parameters=[{"robot_description": description, "use_sim_time": gazebo}],
        )

    def _gazebo(self) -> list[Action]:
        world = WarehouseMap.from_yaml(self.desc_share / "config" / "warehouse.yaml")
        sdf = GazeboWorldWriter().write(
            world, Path(tempfile.gettempdir()) / "warehouse.sdf"
        )
        gz_launch = (
            Path(get_package_share_directory("ros_gz_sim"))
            / "launch"
            / "gz_sim.launch.py"
        )
        start = self.sim_params
        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(gz_launch)),
                launch_arguments={
                    "gz_args": f"-r {sdf}",
                    "on_exit_shutdown": "true",
                }.items(),
            ),
            Node(
                package="ros_gz_sim",
                executable="create",
                output="screen",
                arguments=[
                    "-topic",
                    "robot_description",
                    "-name",
                    "warehouse_bot",
                    "-x",
                    str(start.get("start_x", 1.5)),
                    "-y",
                    str(start.get("start_y", 1.2)),
                    "-z",
                    "0.02",
                    "-Y",
                    str(start.get("start_theta", 0.0)),
                ],
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                output="screen",
                parameters=[
                    {
                        "config_file": str(
                            self.desc_share / "config" / "gz_bridge.yaml"
                        ),
                        "use_sim_time": True,
                    }
                ],
            ),
        ]
