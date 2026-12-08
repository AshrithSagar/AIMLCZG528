"""
Grid localisation with and without ML, side by side, in one command (no ROS, no RViz).

The same drive as `ml_localization.launch.py`: the robot patrols around the shelves, odometry drifts and
sometimes slips. At every scan the localiser scores a grid of candidate poses around its estimate and keeps
the best. Only the grid size differs:

    without ML   always the smallest grid (3x3: cheap, slow to recover from a slip)
                 or always the largest (11x11: recovers, 13x the work)
    with ML      the trained model picks one of GridChoice.sizes (3x3 / 7x7 / 11x11) for every scan

    ros2 run warehouse_ml compare_grid_localization
    ros2 run warehouse_ml compare_grid_localization --laps 2 --seeds 3 --slip-size 0.8

The ROS nodes do the same steps; this is a backup to show the numbers without starting anything.
"""

from __future__ import annotations

import argparse
import math
import time
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from warehouse_lab.models import (
    BeamModel,
    BestPoseLocalizer,
    GridCandidates,
    LidarConfig,
    OdometryMotionModel,
    OdometryReading,
    PatrolRoute,
    Pose2D,
    RouteFollower,
    Scan,
    SimulatedLidar,
    VelocityCommand,
    VelocityMotionModel,
    WarehouseMap,
)

from .features import GridFeatures
from .recommender import GridRecommender
from .trainer import GridModelFile


# ----- how the grid size is chosen ---------------------------------------------------------
class GridSizePolicy(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def size_for(
        self, scan: Scan, estimate: Pose2D, moved: float, turned: float
    ) -> int:
        """The grid size to use for this scan."""


@dataclass(frozen=True)
class FixedGridSize(GridSizePolicy):
    """Without ML: the same grid on every scan."""

    size: int

    @property
    def name(self) -> str:
        return f"fixed {self.size}x{self.size}"

    def size_for(
        self, scan: Scan, estimate: Pose2D, moved: float, turned: float
    ) -> int:
        return self.size


class LearnedGridSize(GridSizePolicy):
    """With ML: the trained model looks at the scan (same features as in training) and picks the size."""

    def __init__(self, recommender: GridRecommender, features: GridFeatures) -> None:
        self.recommender, self.features = recommender, features

    @property
    def name(self) -> str:
        return "ML (" + "/".join(f"{s}x{s}" for s in self.recommender.sizes) + ")"

    def size_for(
        self, scan: Scan, estimate: Pose2D, moved: float, turned: float
    ) -> int:
        return self.recommender.recommend(
            self.features.compute(scan, estimate, moved, turned)
        )


# ----- the drive ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DriveSettings:
    """The same defaults as ml_localization.launch.py and simulator_node."""

    laps: int = 1
    start: Pose2D = field(default_factory=lambda: Pose2D(1.5, 1.2, 0.0))
    rate_hz: float = 20.0
    scan_every: int = 4  # steps: 20 Hz motion, 5 Hz scans
    odom_noise: float = 0.1
    odom_turn_bias: float = 0.05
    slip_rate: float = 0.3  # per second, while driving
    slip_size: float = 0.5  # m
    grid_spacing: float = 0.10  # m
    off_track: float = 0.15  # m: counted as "off track" beyond this
    robot_radius: float = 0.2  # m


@dataclass
class RunResult:
    policy: str
    errors: list[float] = field(default_factory=list)  # m, every step
    sizes: Counter[int] = field(default_factory=Counter)  # grid size -> scans
    candidates: int = 0
    seconds: float = 0.0  # spent correcting
    slips: int = 0

    @property
    def scans(self) -> int:
        return sum(self.sizes.values())

    def merge(self, other: RunResult) -> RunResult:
        return RunResult(
            self.policy,
            self.errors + other.errors,
            self.sizes + other.sizes,
            self.candidates + other.candidates,
            self.seconds + other.seconds,
            self.slips + other.slips,
        )


class ClosedLoopDrive:
    """Simulator + localiser in one loop. The localiser never sees the truth; it is only used to measure the error."""

    def __init__(self, world: WarehouseMap, settings: DriveSettings) -> None:
        self.world, self.s = world, settings
        self.lidar = SimulatedLidar(
            world, LidarConfig(num_beams=GridFeatures.NUM_BEAMS, fov_deg=270.0)
        )
        self.localizer = BestPoseLocalizer(BeamModel(world))
        self.perfect, self.odometry_model = VelocityMotionModel(), OdometryMotionModel()
        k = settings.odom_noise
        self.wheels = VelocityMotionModel((k, k / 10, k / 10, k, k / 10, k / 10))

    def run(self, policy: GridSizePolicy, seed: int) -> RunResult:
        s, rng = (
            self.s,
            np.random.default_rng(seed),
        )  # same seed -> same drive, same slips for every policy
        follower = RouteFollower(PatrolRoute.laps(s.laps))
        truth = odom = estimate = s.start
        odom_at_last_scan, result, dt, step = (
            odom,
            RunResult(policy.name),
            1.0 / s.rate_hz,
            0,
        )

        while not follower.finished:
            u = follower.command(dt)
            truth, u = self._move_truth(truth, u)
            previous_odom, odom = odom, self._move_odometry(odom, u, rng, result)
            estimate = self.odometry_model.predict(
                estimate, OdometryReading(previous_odom, odom)
            )  # predict

            step += 1
            if step % s.scan_every == 0:  # correct
                scan = self.lidar.measure(truth, rng)
                moved, turned = (
                    odom.distance_to(odom_at_last_scan),
                    odom.theta - odom_at_last_scan.theta,
                )
                odom_at_last_scan = odom
                tic = time.perf_counter()
                size = policy.size_for(
                    scan,
                    estimate,
                    moved,
                    math.atan2(math.sin(turned), math.cos(turned)),
                )
                candidates = GridCandidates(size, s.grid_spacing).generate(
                    estimate, rng
                )
                estimate = self.localizer.best(
                    self.localizer.evaluate(scan, candidates)
                ).pose
                result.seconds += time.perf_counter() - tic
                result.sizes[size] += 1
                result.candidates += len(candidates)
            result.errors.append(truth.distance_to(estimate))
        return result

    def _move_truth(
        self, truth: Pose2D, u: VelocityCommand
    ) -> tuple[Pose2D, VelocityCommand]:
        nxt = self.perfect.predict(truth, u)
        if self.world.is_free(nxt.x, nxt.y, clearance=self.s.robot_radius):
            return nxt, u
        return truth, VelocityCommand(
            0.0, 0.0, u.dt
        )  # bumped into something: the wheels stop too

    def _move_odometry(
        self,
        odom: Pose2D,
        u: VelocityCommand,
        rng: np.random.Generator,
        result: RunResult,
    ) -> Pose2D:
        s = self.s
        odom = self.wheels.sample(
            odom, VelocityCommand(u.v, u.w * (1.0 + s.odom_turn_bias), u.dt), rng
        )
        if u.v and rng.random() < s.slip_rate * u.dt:  # a wheel slips: odometry jumps
            result.slips += 1
            direction = rng.uniform(-math.pi, math.pi)
            odom = odom.offset(
                s.slip_size * math.cos(direction),
                s.slip_size * math.sin(direction),
                rng.normal(0, 0.05),
            )
        return odom


# ----- the table -----------------------------------------------------------------------------
class ComparisonTable:
    HEADER = f"{'grid size':<18} {'candidates/scan':>15} {'ms/scan':>8} {'mean error':>11} {'time > 15 cm':>13}  sizes used"

    def __init__(self, off_track: float) -> None:
        self.off_track = off_track

    def row(self, r: RunResult) -> str:
        errors = np.array(r.errors)
        used = ", ".join(
            f"{k}x{k} {100 * v / r.scans:.0f}%" for k, v in sorted(r.sizes.items())
        )
        return (
            f"{r.policy:<18} {r.candidates / r.scans:>15.0f} {1000 * r.seconds / r.scans:>8.1f} "
            f"{errors.mean():>9.3f} m {100 * (errors > self.off_track).mean():>12.0f}%  {used}"
        )

    def render(self, results: list[RunResult]) -> str:
        return "\n".join([self.HEADER, "-" * len(self.HEADER), *map(self.row, results)])


class CompareApp:
    @staticmethod
    def main() -> None:
        parser = argparse.ArgumentParser(
            description="Grid localisation with and without ML, side by side."
        )
        parser.add_argument("--laps", type=int, default=1)
        parser.add_argument(
            "--seeds", type=int, default=2, help="drives to average over"
        )
        parser.add_argument("--slip-size", type=float, default=DriveSettings.slip_size)
        parser.add_argument("--slip-rate", type=float, default=DriveSettings.slip_rate)
        parser.add_argument(
            "--model",
            type=Path,
            default=GridModelFile.DEFAULT,
            help="from train_grid_model",
        )
        parser.add_argument(
            "--world",
            type=Path,
            default=None,
            help="warehouse.yaml (default: the installed one)",
        )
        args = parser.parse_args()

        world = WarehouseMap.from_yaml(args.world or CompareApp._installed_world())
        if GridModelFile.ensure(args.model) is not None:
            print(f"no model at {args.model}: trained one from the shipped dataset")
        settings = DriveSettings(
            laps=args.laps, slip_size=args.slip_size, slip_rate=args.slip_rate
        )
        drive = ClosedLoopDrive(world, settings)
        recommender = GridRecommender(args.model)
        smallest, largest = min(recommender.sizes), max(recommender.sizes)
        policies: list[GridSizePolicy] = [
            FixedGridSize(smallest),
            FixedGridSize(largest),
            LearnedGridSize(recommender, GridFeatures(BeamModel(world))),
        ]

        results = []
        for policy in policies:
            runs = [drive.run(policy, seed) for seed in range(args.seeds)]
            merged = runs[0]
            for r in runs[1:]:
                merged = merged.merge(r)
            results.append(merged)
            print(
                f"  ran {policy.name} ({merged.scans} scans, {merged.slips} slips)",
                flush=True,
            )
        print()
        print(ComparisonTable(settings.off_track).render(results))

    @staticmethod
    def _installed_world() -> Path:
        try:
            from ament_index_python.packages import get_package_share_directory

            return (
                Path(get_package_share_directory("warehouse_description"))
                / "config"
                / "warehouse.yaml"
            )
        except (ImportError, LookupError):
            return (
                Path(__file__).resolve().parents[2]
                / "warehouse_description"
                / "config"
                / "warehouse.yaml"
            )
