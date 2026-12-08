"""
patrol_node: drives the robot around the shelves by publishing /cmd_vel from code (no teleop).

The route is a list of simple moves: drive forward d metres, or turn by an angle (models/route.py).
It is "open loop": it only counts time, it never checks where the robot actually is.

  pub  /cmd_vel   geometry_msgs/Twist

  ros2 run warehouse_lab patrol_node --ros-args -p laps:=2 -p speed:=0.4
"""

from __future__ import annotations

from geometry_msgs.msg import Twist

from ..models import PatrolRoute, RouteFollower
from .ros_tools import WarehouseNode


class PatrolNode(WarehouseNode):
    RATE = 20.0  # Hz

    def __init__(self) -> None:
        super().__init__("patrol_node")
        moves = PatrolRoute.laps(self.param("laps", 1))
        self.follower = RouteFollower(
            moves, self.param("speed", 0.3), self.param("turn_speed", 0.5)
        )
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.timer = self.create_timer(1.0 / self.RATE, self._tick)
        self.get_logger().info(f"Patrolling: {len(moves)} moves")

    def _tick(self) -> None:
        if self.follower.finished:
            self.pub.publish(Twist())
            self.get_logger().info("Patrol finished")
            self.timer.cancel()
            return
        u = self.follower.command(1.0 / self.RATE)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = u.v, u.w
        self.pub.publish(cmd)
