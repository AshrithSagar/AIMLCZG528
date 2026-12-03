"""
patrol_node: drives the robot around the shelves by publishing /cmd_vel from code (no teleop).

The route is a list of simple moves: drive forward d metres, or turn by an angle.
It is "open loop": it only counts time, it never checks where the robot actually is.

  pub  /cmd_vel   geometry_msgs/Twist

  ros2 run warehouse_lab patrol_node --ros-args -p laps:=2 -p speed:=0.4
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from geometry_msgs.msg import Twist

from .ros_tools import WarehouseNode


@dataclass(frozen=True)
class Move:
    distance: float = 0.0  # m, forward
    angle: float = 0.0  # rad, counter-clockwise


class PatrolNode(WarehouseNode):
    # one lap of the corridor around the three shelves, starting at the dock facing east
    LAP = (
        Move(distance=7.7),
        Move(angle=math.pi / 2),
        Move(distance=5.6),
        Move(angle=math.pi / 2),
        Move(distance=7.7),
        Move(angle=math.pi / 2),
        Move(distance=5.6),
        Move(angle=math.pi / 2),
    )
    RATE = 20.0  # Hz

    def __init__(self) -> None:
        super().__init__("patrol_node")
        self.speed, self.turn_speed = self.param("speed", 0.3), self.param("turn_speed", 0.5)
        self.moves = list(self.LAP) * self.param("laps", 1)
        self.index, self.elapsed = 0, 0.0
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.timer = self.create_timer(1.0 / self.RATE, self._tick)
        self.get_logger().info(f"Patrolling: {len(self.moves)} moves")

    def _tick(self) -> None:
        if self.index >= len(self.moves):
            self.pub.publish(Twist())
            self.get_logger().info("Patrol finished")
            self.timer.cancel()
            return
        move = self.moves[self.index]
        cmd = Twist()
        if move.distance:
            cmd.linear.x, duration = self.speed, move.distance / self.speed
        else:
            cmd.angular.z, duration = math.copysign(self.turn_speed, move.angle), abs(move.angle) / self.turn_speed
        self.pub.publish(cmd)
        self.elapsed += 1.0 / self.RATE
        if self.elapsed >= duration:
            self.index, self.elapsed = self.index + 1, 0.0
