"""
Building the training data, in simulation (no ROS needed).

One row = one moment when a scan arrives:

    1. put the robot at a random free pose in the warehouse (the truth)
    2. make up how wrong the odometry-based estimate is: usually a little, sometimes (a wheel slip) a lot
    3. take a noisy scan from the true pose
    4. features: what the robot knows (see features.py)
    5. label: the SMALLEST grid (GridChoice.sizes: 3x3, 7x7 or 11x11) that would have found the true pose
       (rows where no grid finds it are left out: no grid size can help there)

    ros2 run warehouse_ml generate_grid_dataset --rows 3000 --out grid_dataset.csv
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from warehouse_lab.models import (
    BeamModel,
    BestPoseLocalizer,
    GridCandidates,
    LidarConfig,
    Pose2D,
    Scan,
    SimulatedLidar,
    WarehouseMap,
)

from .features import GridFeatures


@dataclass(frozen=True)
class GridChoice:
    """The grid sizes the model can recommend (the classes), and what counts as "found"."""

    sizes: tuple[int, ...] = (
        3,
        7,
        11,
    )  # odd, so the estimate is the centre cell; reach 0.1 / 0.3 / 0.5 m
    spacing: float = 0.10  # m, between grid points
    found_within: float = 0.10  # m: "found" = the best candidate is this close to the truth (one grid step)


class GridDatasetGenerator:
    def __init__(
        self, world: WarehouseMap, choice: GridChoice | None = None, seed: int = 0
    ) -> None:
        self.world, self.choice = world, choice or GridChoice()
        self.rng = np.random.default_rng(seed)
        self.lidar = SimulatedLidar(
            world, LidarConfig(num_beams=GridFeatures.NUM_BEAMS, fov_deg=270.0)
        )
        model = BeamModel(world)
        self.features = GridFeatures(model)
        self.localizer = BestPoseLocalizer(model)

    def row(self) -> tuple[np.ndarray, int | None]:
        truth = self._random_free_pose()
        moved, turned = (
            self.rng.uniform(0.0, 0.08),
            self.rng.uniform(-0.1, 0.1),
        )  # since the last scan
        estimate = truth.offset(*self._estimate_error())
        scan = self.lidar.measure(truth, self.rng)
        return self.features.compute(scan, estimate, moved, turned), self._label(
            scan, estimate, truth
        )

    def generate(self, rows: int) -> tuple[np.ndarray, np.ndarray]:
        data = [(x, y) for x, y in (self.row() for _ in range(rows)) if y is not None]
        return np.array([x for x, _ in data]), np.array([y for _, y in data])

    def _estimate_error(self) -> tuple[float, float, float]:
        """How wrong the estimate is: a little drift half of the time, a slip of 0.1-0.6 m the other half (the simulator slips 0.5 m)."""
        size = (
            self.rng.uniform(0.1, 0.6)
            if self.rng.random() < 0.5
            else abs(self.rng.normal(0.0, 0.04))
        )
        direction = self.rng.uniform(-math.pi, math.pi)
        return (
            size * math.cos(direction),
            size * math.sin(direction),
            self.rng.normal(0.0, 0.03),
        )

    def _label(self, scan: Scan, estimate: Pose2D, truth: Pose2D) -> int | None:
        """Index of the smallest grid whose best candidate is close to the truth; None if none is."""
        c = self.choice
        for i, size in enumerate(c.sizes):
            candidates = GridCandidates(size, c.spacing).generate(estimate, self.rng)
            best = self.localizer.best(self.localizer.evaluate(scan, candidates)).pose
            if best.distance_to(truth) <= c.found_within:
                return i
        return None

    def _random_free_pose(self) -> Pose2D:
        while True:
            x, y = (
                self.rng.uniform(0.0, self.world.width),
                self.rng.uniform(0.0, self.world.height),
            )
            if self.world.is_free(x, y, clearance=0.25):
                return Pose2D(x, y, self.rng.uniform(-math.pi, math.pi))


class GridDatasetFile:
    """The dataset as a CSV file: one header line with the feature names and `label`."""

    @staticmethod
    def save(path: Path, x: np.ndarray, y: np.ndarray) -> None:
        header = ",".join([*GridFeatures.names(), "label"])
        np.savetxt(
            path,
            np.column_stack([x, y]),
            delimiter=",",
            header=header,
            comments="",
            fmt="%.5g",
        )

    @staticmethod
    def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
        data = np.loadtxt(path, delimiter=",", skiprows=1)
        return data[:, :-1], data[:, -1].astype(int)


class GenerateDatasetApp:
    @staticmethod
    def main() -> None:
        from ament_index_python.packages import get_package_share_directory

        parser = argparse.ArgumentParser(
            description="Generate the grid-size dataset in simulation."
        )
        parser.add_argument(
            "--rows",
            type=int,
            default=3000,
            help="attempts; rows no grid can fix are dropped",
        )
        parser.add_argument("--out", type=Path, default=Path("grid_dataset.csv"))
        parser.add_argument("--seed", type=int, default=0)
        args = parser.parse_args()
        world_yaml = (
            Path(get_package_share_directory("warehouse_description"))
            / "config"
            / "warehouse.yaml"
        )
        x, y = GridDatasetGenerator(
            WarehouseMap.from_yaml(world_yaml), seed=args.seed
        ).generate(args.rows)
        GridDatasetFile.save(args.out, x, y)
        print(
            f"wrote {len(y)} rows to {args.out}; label counts "
            + ", ".join(
                f"{s}x{s}: {n}"
                for s, n in zip(
                    GridChoice().sizes,
                    np.bincount(y, minlength=len(GridChoice().sizes)),
                    strict=True,
                )
            )
        )
