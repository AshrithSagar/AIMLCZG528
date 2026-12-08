"""
Turns ROS messages into controls u for a motion model, so the two models are swappable:

    motion_model := velocity   u from /cmd_vel   (what we TOLD the robot to do)
    motion_model := odometry   u from /odom      (what the wheels SAY the robot did)

    MotionInput.create(node, "velocity", on_control)   ->  calls on_control(model, u) for every new u
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

from ..models import (
    MotionModel,
    OdometryMotionModel,
    OdometryReading,
    Pose2D,
    VelocityCommand,
    VelocityMotionModel,
)
from .ros_tools import Convert

OnControl = Callable[[MotionModel, VelocityCommand | OdometryReading], None]


class MotionInput(ABC):
    KINDS = ("velocity", "odometry")

    def __init__(self, node: Node, model: MotionModel, on_control: OnControl) -> None:
        self.node, self.model, self.on_control = node, model, on_control

    @classmethod
    def create(
        cls, node: Node, kind: str, on_control: OnControl, noise_scale: float = 1.0
    ) -> MotionInput:
        if kind == "velocity":
            a = tuple(noise_scale * x for x in (0.1, 0.01, 0.01, 0.1, 0.01, 0.01))
            return VelocityInput(node, VelocityMotionModel(a), on_control)  # type: ignore[arg-type]
        if kind == "odometry":
            a = tuple(noise_scale * x for x in (0.05, 0.05, 0.05, 0.05))
            return OdometryInput(node, OdometryMotionModel(a), on_control)  # type: ignore[arg-type]
        raise ValueError(f"motion_model must be one of {cls.KINDS}, not '{kind}'")

    @property
    @abstractmethod
    def topic(self) -> str: ...


class VelocityInput(MotionInput):
    """Every 0.1 s: u = (the last /cmd_vel, dt = 0.1 s). No recent command means standing still."""

    PERIOD, TIMEOUT = 0.1, 0.5

    def __init__(
        self, node: Node, model: VelocityMotionModel, on_control: OnControl
    ) -> None:
        super().__init__(node, model, on_control)
        self.cmd, self.stamp = Twist(), 0.0
        node.create_subscription(Twist, self.topic, self._on_cmd, 10)
        node.create_timer(self.PERIOD, self._tick)

    @property
    def topic(self) -> str:
        return "/cmd_vel"

    def _on_cmd(self, msg: Twist) -> None:
        self.cmd, self.stamp = msg, time.monotonic()

    def _tick(self) -> None:
        if time.monotonic() - self.stamp < self.TIMEOUT:
            self.on_control(
                self.model,
                VelocityCommand(self.cmd.linear.x, self.cmd.angular.z, self.PERIOD),
            )


class OdometryInput(MotionInput):
    """For every new /odom message: u = (previous odometry pose, this odometry pose)."""

    MIN_MOTION = 1e-4  # ignore messages where the robot didn't move

    def __init__(
        self, node: Node, model: OdometryMotionModel, on_control: OnControl
    ) -> None:
        super().__init__(node, model, on_control)
        self.previous: Pose2D | None = None
        node.create_subscription(Odometry, self.topic, self._on_odom, 10)

    @property
    def topic(self) -> str:
        return "/odom"

    def _on_odom(self, msg: Odometry) -> None:
        current = Convert.pose2d(msg)
        if self.previous is not None and (
            current.distance_to(self.previous) > self.MIN_MOTION
            or current.heading_error_to(self.previous) > self.MIN_MOTION
        ):
            self.on_control(self.model, OdometryReading(self.previous, current))
            self.previous = current
        elif self.previous is None:
            self.previous = current
