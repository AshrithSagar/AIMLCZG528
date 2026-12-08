"""The map m: the warehouse as a set of boxes, and what a range sensor would see in it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .geometry import FloatArray, Pose2D


@dataclass(frozen=True)
class Box:
    """An axis-aligned obstacle (a wall, a shelf, ...)."""

    name: str
    x: float
    y: float
    size_x: float
    size_y: float

    @property
    def x_min(self) -> float:
        return self.x - self.size_x / 2

    @property
    def x_max(self) -> float:
        return self.x + self.size_x / 2

    @property
    def y_min(self) -> float:
        return self.y - self.size_y / 2

    @property
    def y_max(self) -> float:
        return self.y + self.size_y / 2


class WarehouseMap:
    """The known map m. Knows its obstacles and can ray-cast into them."""

    def __init__(self, width: float, height: float, boxes: list[Box]) -> None:
        self.width = width
        self.height = height
        self.boxes = boxes
        # (4, n_boxes) array of box bounds, for fast ray casting
        self._bounds = np.array([[b.x_min, b.x_max, b.y_min, b.y_max] for b in boxes]).T

    @classmethod
    def from_yaml(cls, path: str | Path) -> WarehouseMap:
        data = yaml.safe_load(Path(path).read_text())
        return cls(data["width"], data["height"], [Box(**b) for b in data["boxes"]])

    def ray_cast(
        self, pose: Pose2D, beam_angles: FloatArray, max_range: float
    ) -> FloatArray:
        """
        Distance along each beam to the first obstacle: the *expected* ranges z_e.

        beam_angles are relative to the robot's heading. A beam that hits nothing returns max_range.
        Uses the slab method: a ray enters a box when it is inside both its x-slab and its y-slab.
        """
        angles = pose.theta + np.asarray(beam_angles, dtype=float)
        dx = np.cos(angles)[:, None]  # (n_beams, 1)
        dy = np.sin(angles)[:, None]
        dx = np.where(
            np.abs(dx) < 1e-12, 1e-12, dx
        )  # avoid dividing by zero for axis-parallel beams
        dy = np.where(np.abs(dy) < 1e-12, 1e-12, dy)
        x_min, x_max, y_min, y_max = self._bounds  # each (n_boxes,)

        tx1, tx2 = (x_min - pose.x) / dx, (x_max - pose.x) / dx  # (n_beams, n_boxes)
        ty1, ty2 = (y_min - pose.y) / dy, (y_max - pose.y) / dy
        t_enter = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        t_exit = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))

        hit = (t_exit >= t_enter) & (t_exit > 0)
        distance = np.where(hit, np.maximum(t_enter, 0.0), np.inf)
        return np.minimum(distance.min(axis=1), max_range)

    def is_free(self, x: float, y: float, clearance: float = 0.0) -> bool:
        """True if the point is inside the map and at least `clearance` away from every box."""
        if not (
            clearance <= x <= self.width - clearance
            and clearance <= y <= self.height - clearance
        ):
            return False
        return not any(
            b.x_min - clearance <= x <= b.x_max + clearance
            and b.y_min - clearance <= y <= b.y_max + clearance
            for b in self.boxes
        )

    def occupancy(self, resolution: float) -> np.ndarray:
        """The map as an occupancy grid (rows = y, cols = x; True = occupied), for RViz."""
        rows, cols = round(self.height / resolution), round(self.width / resolution)
        ys = (np.arange(rows) + 0.5) * resolution
        xs = (np.arange(cols) + 0.5) * resolution
        grid = np.zeros((rows, cols), dtype=bool)
        for b in self.boxes:
            grid |= (
                (ys[:, None] >= b.y_min)
                & (ys[:, None] <= b.y_max)
                & (xs[None, :] >= b.x_min)
                & (xs[None, :] <= b.x_max)
            )
        return grid
