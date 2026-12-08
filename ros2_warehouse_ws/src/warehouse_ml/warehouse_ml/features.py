"""
The features the ML model sees: what the robot knows at the moment a scan arrives.

    z_1 .. z_9      the beam readings                                   (the scan)
    moved, turned   how far / how much the robot moved since the last scan (odometry)
    x, y, theta     the robot's estimated pose
    nearest         the shortest beam: how close the nearest obstacle is
    fit             how well the scan fits the estimated pose: mean log p(z_k | x, m) per beam

The same class is used to build the training data and, in the ROS node, to feed the trained model,
so the model always sees exactly what it was trained on.
"""

from __future__ import annotations

import numpy as np

from warehouse_lab.models import FloatArray, Pose2D, Scan, SensorModel


class GridFeatures:
    NUM_BEAMS = 9

    def __init__(self, sensor_model: SensorModel) -> None:
        self.sensor_model = sensor_model

    @classmethod
    def names(cls) -> list[str]:
        return [f"z_{k + 1}" for k in range(cls.NUM_BEAMS)] + [
            "moved",
            "turned",
            "x",
            "y",
            "theta",
            "nearest",
            "fit",
        ]

    def compute(
        self, scan: Scan, pose: Pose2D, moved: float, turned: float
    ) -> FloatArray:
        if scan.num_beams != self.NUM_BEAMS:
            raise ValueError(
                f"the model was trained on {self.NUM_BEAMS} beams, got {scan.num_beams}"
            )
        fit = self.sensor_model.log_likelihood(scan, pose) / scan.num_beams
        return np.array(
            [
                *scan.ranges,
                moved,
                abs(turned),
                pose.x,
                pose.y,
                pose.theta,
                scan.ranges.min(),
                fit,
            ]
        )
