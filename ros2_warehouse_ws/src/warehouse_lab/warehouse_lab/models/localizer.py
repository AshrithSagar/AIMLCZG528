"""
Localisation by picking the most likely pose:

    1. guess a few candidate poses (hypotheses) near where we think the robot is
    2. score each one with the sensor model: p(z | x_i, m)
    3. normalise the scores into probabilities, and keep the best one

    CandidateGenerator       the interface: where to look
    RandomCandidates         a few random guesses around the current estimate (W1)
    GridCandidates           a regular grid of guesses around the current estimate (W2)
    BestPoseLocalizer        scores the candidates and picks the best
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .geometry import Pose2D
from .lidar import Scan
from .sensor_model import SensorModel


class CandidateGenerator(ABC):
    @abstractmethod
    def generate(self, center: Pose2D, rng: np.random.Generator) -> list[Pose2D]:
        """Candidate poses around `center`. The first one is always `center` itself."""


@dataclass(frozen=True)
class RandomCandidates(CandidateGenerator):
    count: int = 3
    sigma_xy: float = 0.15  # m
    sigma_theta: float = 0.10  # rad

    def generate(self, center: Pose2D, rng: np.random.Generator) -> list[Pose2D]:
        others = [
            center.offset(
                *rng.normal(0.0, self.sigma_xy, 2), rng.normal(0.0, self.sigma_theta)
            )
            for _ in range(self.count - 1)
        ]
        return [center, *others]


@dataclass(frozen=True)
class GridCandidates(CandidateGenerator):
    """
    A size x size grid of positions around the estimate, `spacing` apart, each with three headings
    (turned -heading_step, 0, +heading_step). size 3 covers +-1 spacing, size 5 +-2, size 7 +-3. (W2)
    """

    size: int = 3  # odd: 3, 5, 7, ...
    spacing: float = 0.10  # m
    heading_step: float = 0.05  # rad

    def generate(self, center: Pose2D, rng: np.random.Generator) -> list[Pose2D]:
        half = self.size // 2
        offsets = [
            (i * self.spacing, j * self.spacing, k * self.heading_step)
            for i in range(-half, half + 1)
            for j in range(-half, half + 1)
            for k in (-1, 0, 1)
        ]
        offsets.sort(key=lambda o: o != (0.0, 0.0, 0.0))  # the centre itself first
        return [center.offset(dx, dy, dth) for dx, dy, dth in offsets]

    @property
    def reach(self) -> float:
        """How far from the estimate the grid looks (m)."""
        return (self.size // 2) * self.spacing


@dataclass(frozen=True)
class Hypothesis:
    pose: Pose2D
    log_likelihood: float
    probability: float  # normalised over all candidates


class BestPoseLocalizer:
    def __init__(self, sensor_model: SensorModel) -> None:
        self.sensor_model = sensor_model

    def evaluate(self, scan: Scan, candidates: list[Pose2D]) -> list[Hypothesis]:
        log_l = np.array(
            [self.sensor_model.log_likelihood(scan, pose) for pose in candidates]
        )
        # p_i = L_i / sum_j L_j, computed in log space so tiny likelihoods don't become 0
        weights = np.exp(log_l - log_l.max())
        probs = weights / weights.sum()
        return [
            Hypothesis(pose, float(ll), float(p))
            for pose, ll, p in zip(candidates, log_l, probs, strict=True)
        ]

    @staticmethod
    def best(hypotheses: list[Hypothesis]) -> Hypothesis:
        return max(hypotheses, key=lambda h: h.probability)
