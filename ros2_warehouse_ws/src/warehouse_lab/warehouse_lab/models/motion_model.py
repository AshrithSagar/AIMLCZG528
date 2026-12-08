"""
Motion models: p(x_t | u_t, x_{t-1}), "where can the robot be after this control?"

    MotionModel            the interface, for any kind of control u
    VelocityMotionModel    u = commanded velocities (v, w) for dt seconds   (Probabilistic Robotics, Table 5.3)
    OdometryMotionModel    u = two consecutive odometry poses               (Probabilistic Robotics, Table 5.6)

Both offer the same two operations:
    predict(x, u)        where the robot ends up if nothing goes wrong (no noise)
    sample(x, u, rng)    one random possibility, with the model's noise added
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np

from .geometry import Angle, Pose2D


@dataclass(frozen=True)
class VelocityCommand:
    """u = (v, w): drive at v m/s while turning at w rad/s, for dt seconds."""

    v: float
    w: float
    dt: float


@dataclass(frozen=True)
class OdometryReading:
    """u = the robot's odometry pose before and after the motion (in the odometry's own frame)."""

    previous: Pose2D
    current: Pose2D


ControlT = TypeVar("ControlT", VelocityCommand, OdometryReading)


class MotionModel(ABC, Generic[ControlT]):
    @abstractmethod
    def predict(self, pose: Pose2D, u: ControlT) -> Pose2D:
        """The noise-free motion."""

    @abstractmethod
    def sample(self, pose: Pose2D, u: ControlT, rng: np.random.Generator) -> Pose2D:
        """A random pose drawn from p(x_t | u_t, x_{t-1})."""

    @staticmethod
    def _noise(rng: np.random.Generator, variance: float) -> float:
        return float(rng.normal(0.0, math.sqrt(max(variance, 0.0))))


class VelocityMotionModel(MotionModel[VelocityCommand]):
    """
    The robot follows a circular arc. Noise: the robot doesn't drive exactly the commanded v and w,
    and ends up turned by an extra small angle. Noise grows with speed: alpha1..alpha6.
    """

    def __init__(
        self,
        alphas: tuple[float, float, float, float, float, float] = (
            0.1,
            0.01,
            0.01,
            0.1,
            0.01,
            0.01,
        ),
    ) -> None:
        self.a = alphas

    def predict(self, pose: Pose2D, u: VelocityCommand) -> Pose2D:
        return self._move(pose, u.v, u.w, 0.0, u.dt)

    def sample(
        self, pose: Pose2D, u: VelocityCommand, rng: np.random.Generator
    ) -> Pose2D:
        a1, a2, a3, a4, a5, a6 = self.a
        v2, w2 = u.v**2, u.w**2
        v = u.v + self._noise(rng, a1 * v2 + a2 * w2)
        w = u.w + self._noise(rng, a3 * v2 + a4 * w2)
        gamma = self._noise(rng, a5 * v2 + a6 * w2)
        return self._move(pose, v, w, gamma, u.dt)

    @staticmethod
    def _move(pose: Pose2D, v: float, w: float, gamma: float, dt: float) -> Pose2D:
        if abs(w) < 1e-9:  # straight line
            x = pose.x + v * dt * math.cos(pose.theta)
            y = pose.y + v * dt * math.sin(pose.theta)
        else:  # arc of radius v / w
            r = v / w
            x = pose.x - r * math.sin(pose.theta) + r * math.sin(pose.theta + w * dt)
            y = pose.y + r * math.cos(pose.theta) - r * math.cos(pose.theta + w * dt)
        return Pose2D(x, y, Angle.wrap(pose.theta + (w + gamma) * dt))


class OdometryMotionModel(MotionModel[OdometryReading]):
    """
    Odometry's motion is split into three steps: turn (rot1), drive straight (trans), turn again (rot2).
    The same three steps are applied to our pose estimate. Noise: each step is a bit off: alpha1..alpha4.
    """

    def __init__(
        self, alphas: tuple[float, float, float, float] = (0.05, 0.05, 0.05, 0.05)
    ) -> None:
        self.a = alphas

    def predict(self, pose: Pose2D, u: OdometryReading) -> Pose2D:
        return self._apply(pose, *self.decompose(u))

    def sample(
        self, pose: Pose2D, u: OdometryReading, rng: np.random.Generator
    ) -> Pose2D:
        a1, a2, a3, a4 = self.a
        rot1, trans, rot2 = self.decompose(u)
        rot1_n = rot1 - self._noise(rng, a1 * rot1**2 + a2 * trans**2)
        trans_n = trans - self._noise(rng, a3 * trans**2 + a4 * (rot1**2 + rot2**2))
        rot2_n = rot2 - self._noise(rng, a1 * rot2**2 + a2 * trans**2)
        return self._apply(pose, rot1_n, trans_n, rot2_n)

    @staticmethod
    def decompose(u: OdometryReading) -> tuple[float, float, float]:
        p, c = u.previous, u.current
        trans = math.hypot(c.x - p.x, c.y - p.y)
        # turning in place: the direction of a ~0 m move is meaningless, so put all the turn in rot2
        rot1 = (
            Angle.wrap(math.atan2(c.y - p.y, c.x - p.x) - p.theta)
            if trans > 1e-4
            else 0.0
        )
        rot2 = Angle.wrap(c.theta - p.theta - rot1)
        return rot1, trans, rot2

    @staticmethod
    def _apply(pose: Pose2D, rot1: float, trans: float, rot2: float) -> Pose2D:
        heading = pose.theta + rot1
        return Pose2D(
            pose.x + trans * math.cos(heading),
            pose.y + trans * math.sin(heading),
            Angle.wrap(heading + rot2),
        )
