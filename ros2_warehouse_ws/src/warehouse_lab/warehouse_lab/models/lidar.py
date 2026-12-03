"""A simulated range sensor: a few beams, each with Gaussian noise."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geometry import FloatArray, Pose2D
from .world import WarehouseMap


@dataclass(frozen=True)
class Scan:
    """One range scan z = (z_1 .. z_K): beam angles (relative to the robot's heading) and measured ranges."""

    angles: FloatArray
    ranges: FloatArray
    max_range: float

    @property
    def num_beams(self) -> int:
        return len(self.ranges)


@dataclass(frozen=True)
class LidarConfig:
    num_beams: int = 3
    fov_deg: float = 90.0  # beams are spread evenly across this field of view
    max_range: float = 10.0
    noise_std: float = 0.05  # metres

    def beam_angles(self) -> FloatArray:
        if self.num_beams == 1:
            return np.zeros(1)
        half = math.radians(self.fov_deg) / 2
        return np.linspace(-half, half, self.num_beams)


class SimulatedLidar:
    """Measures the true ranges with a ray cast, then adds noise: z_m = z_true + noise."""

    def __init__(self, world: WarehouseMap, config: LidarConfig) -> None:
        self.world = world
        self.config = config

    def measure(self, true_pose: Pose2D, rng: np.random.Generator) -> Scan:
        c = self.config
        angles = c.beam_angles()
        true_ranges = self.world.ray_cast(true_pose, angles, c.max_range)
        noisy = true_ranges + rng.normal(0.0, c.noise_std, size=len(angles))
        return Scan(angles, np.clip(noisy, 0.0, c.max_range), c.max_range)
