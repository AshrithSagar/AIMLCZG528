"""
Sensor models: p(z | x, m), "how likely is this scan z if the robot is at pose x in map m?"

    SensorModel      the interface: score a scan at a pose
    BeamModel        the beam model from class (Probabilistic Robotics, Table 6.1)

Each beam is scored on its own, then the beams are multiplied (assumed independent):
    p(z | x, m) = p(z_1 | x, m) * p(z_2 | x, m) * ... * p(z_K | x, m)
We add log-probabilities instead of multiplying, so many small numbers don't underflow to 0.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .geometry import FloatArray, Pose2D
from .lidar import Scan
from .world import WarehouseMap


class SensorModel(ABC):
    """p(z | x, m) for a known map m."""

    def __init__(self, world: WarehouseMap) -> None:
        self.world = world

    def expected_ranges(self, scan: Scan, pose: Pose2D) -> FloatArray:
        """z_e: what each beam *should* measure if the robot were at `pose`."""
        return self.world.ray_cast(pose, scan.angles, scan.max_range)

    @abstractmethod
    def beam_probabilities(self, scan: Scan, pose: Pose2D) -> FloatArray:
        """p(z_k | x, m) for every beam k."""

    def log_likelihood(self, scan: Scan, pose: Pose2D) -> float:
        """log p(z | x, m) = sum over beams of log p(z_k | x, m)."""
        return float(np.sum(np.log(self.beam_probabilities(scan, pose) + 1e-300)))

    def likelihood(self, scan: Scan, pose: Pose2D) -> float:
        return math.exp(self.log_likelihood(scan, pose))


@dataclass(frozen=True)
class BeamModelParams:
    z_hit: float = 0.80  # weights of the four parts of the mixture (they sum to 1)
    z_short: float = 0.10
    z_max: float = 0.05
    z_rand: float = 0.05
    sigma_hit: float = 0.10  # m: spread of a correct reading around z_e
    lambda_short: float = (
        0.5  # 1/m: how fast unexpected short readings become less likely
    )


class BeamModel(SensorModel):
    """
    Each beam's reading z is explained by a mixture of four causes:

        hit    the beam hit what the map says              Gaussian around z_e
        short  something not in the map is in the way      exponential, only for z < z_e
        max    the beam returned nothing                   a spike at max_range
        rand   unexplained noise                           uniform over [0, max_range]
    """

    def __init__(
        self, world: WarehouseMap, params: BeamModelParams | None = None
    ) -> None:
        super().__init__(world)
        self.params = params or BeamModelParams()

    def components(self, scan: Scan, pose: Pose2D) -> dict[str, FloatArray]:
        """The four parts of the mixture for every beam (already weighted)."""
        p = self.params
        z, z_e, z_max = scan.ranges, self.expected_ranges(scan, pose), scan.max_range

        hit = np.exp(-0.5 * ((z - z_e) / p.sigma_hit) ** 2) / (
            p.sigma_hit * math.sqrt(2 * math.pi)
        )
        eta = 1.0 / (
            1.0 - np.exp(-p.lambda_short * z_e) + 1e-12
        )  # normalises the exponential over [0, z_e]
        short = np.where(
            z < z_e, eta * p.lambda_short * np.exp(-p.lambda_short * z), 0.0
        )
        at_max = (z >= z_max - 1e-6).astype(float)
        rand = np.full_like(z, 1.0 / z_max)

        return {
            "hit": p.z_hit * hit,
            "short": p.z_short * short,
            "max": p.z_max * at_max,
            "rand": p.z_rand * rand,
        }

    def beam_probabilities(self, scan: Scan, pose: Pose2D) -> FloatArray:
        return sum(self.components(scan, pose).values())
