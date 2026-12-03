"""Poses and angles in 2-D."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class Angle:
    @staticmethod
    def wrap(a: float) -> float:
        """Wrap an angle to (-pi, pi]."""
        return math.atan2(math.sin(a), math.cos(a))


@dataclass(frozen=True)
class Pose2D:
    """Robot pose in the map frame: position (m) and heading theta (rad)."""

    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0

    def distance_to(self, other: Pose2D) -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def heading_error_to(self, other: Pose2D) -> float:
        return abs(Angle.wrap(self.theta - other.theta))

    def offset(self, dx: float, dy: float, dtheta: float) -> Pose2D:
        """A pose shifted by (dx, dy) in the map frame and turned by dtheta."""
        return Pose2D(self.x + dx, self.y + dy, Angle.wrap(self.theta + dtheta))

    def __str__(self) -> str:
        return f"({self.x:.2f}, {self.y:.2f}, {math.degrees(self.theta):.0f}°)"
