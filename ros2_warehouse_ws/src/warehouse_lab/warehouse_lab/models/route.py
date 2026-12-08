"""
The patrol route, without ROS: a list of simple moves, and a follower that turns them into velocity commands.

    Move            drive forward d metres, or turn by an angle
    PatrolRoute     one lap of the corridor around the three shelves, starting at the dock facing east
    RouteFollower   open loop: it only counts time, it never checks where the robot actually is

Used by patrol_node (ROS) and by the offline comparison in warehouse_ml (no ROS).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .motion_model import VelocityCommand


@dataclass(frozen=True)
class Move:
    distance: float = 0.0  # m, forward
    angle: float = 0.0  # rad, counter-clockwise


class PatrolRoute:
    LAP: tuple[Move, ...] = (
        Move(distance=7.7),
        Move(angle=math.pi / 2),
        Move(distance=5.6),
        Move(angle=math.pi / 2),
        Move(distance=7.7),
        Move(angle=math.pi / 2),
        Move(distance=5.6),
        Move(angle=math.pi / 2),
    )

    @classmethod
    def laps(cls, count: int) -> list[Move]:
        return list(cls.LAP) * count


class RouteFollower:
    """Plays a list of moves at a fixed speed: one velocity command per tick of `dt` seconds."""

    def __init__(
        self, moves: list[Move], speed: float = 0.3, turn_speed: float = 0.5
    ) -> None:
        self.moves, self.speed, self.turn_speed = moves, speed, turn_speed
        self.index, self.elapsed = 0, 0.0

    @property
    def finished(self) -> bool:
        return self.index >= len(self.moves)

    def command(self, dt: float) -> VelocityCommand:
        """The command for the next `dt` seconds (standing still once the route is done)."""
        if self.finished:
            return VelocityCommand(0.0, 0.0, dt)
        move = self.moves[self.index]
        if move.distance:
            u, duration = (
                VelocityCommand(self.speed, 0.0, dt),
                move.distance / self.speed,
            )
        else:
            u = VelocityCommand(0.0, math.copysign(self.turn_speed, move.angle), dt)
            duration = abs(move.angle) / self.turn_speed
        self.elapsed += dt
        if self.elapsed >= duration - 1e-9:
            self.index, self.elapsed = self.index + 1, 0.0
        return u
