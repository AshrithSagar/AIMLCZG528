"""
sensor_model_node: the beam model at the robot's KNOWN pose (W1, part 1).

For every scan it compares, beam by beam,
    z_m   what the sensor measured                (/scan)
    z_e   what the map says it should measure     (ray cast from the known pose into the map)
and scores the difference with the beam model: p(z_k | x, m).

  sub  /scan                       sensor_msgs/LaserScan
       /ground_truth/odom          nav_msgs/Odometry      the known pose x
  pub  /sensor_model/expected_scan sensor_msgs/LaserScan  z_e, drawn like a real scan
       /sensor_model/markers       MarkerArray            measured rays (red), expected rays (green), values as text

  ros2 param set /sensor_model_node sigma_hit 0.2    how much error the model tolerates
"""

from __future__ import annotations

import math

import numpy as np
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray

from ..models import BeamModel, BeamModelParams, Pose2D, Scan
from .ros_tools import QoS, Convert, MarkerMaker, WarehouseNode

RED, GREEN, WHITE = (0.9, 0.2, 0.2, 1.0), (0.2, 0.85, 0.3, 1.0), (1.0, 1.0, 1.0, 1.0)


class SensorModelNode(WarehouseNode):
    MAX_LABELLED_BEAMS = 12  # with more beams, per-beam text gets unreadable

    def __init__(self) -> None:
        super().__init__("sensor_model_node")
        self.pose: Pose2D | None = None
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_pose, 10)
        self.create_subscription(LaserScan, "/scan", self._on_scan, QoS.sensor())
        self.expected_pub = self.create_publisher(
            LaserScan, "/sensor_model/expected_scan", 10
        )
        self.marker_pub = self.create_publisher(
            MarkerArray, "/sensor_model/markers", 10
        )

    def _model(self) -> BeamModel:
        """Re-read the parameters each time, so `ros2 param set` takes effect at the next scan."""
        d = BeamModelParams()
        return BeamModel(
            self.world,
            BeamModelParams(
                z_hit=self.param("z_hit", d.z_hit),
                z_short=self.param("z_short", d.z_short),
                z_max=self.param("z_max", d.z_max),
                z_rand=self.param("z_rand", d.z_rand),
                sigma_hit=self.param("sigma_hit", d.sigma_hit),
                lambda_short=self.param("lambda_short", d.lambda_short),
            ),
        )

    def _on_pose(self, msg: Odometry) -> None:
        self.pose = Convert.pose2d(msg)

    def _on_scan(self, msg: LaserScan) -> None:
        if self.pose is None:
            return
        scan, pose, model = Convert.scan(msg), self.pose, self._model()
        z_e = model.expected_ranges(scan, pose)
        p_beam = model.beam_probabilities(scan, pose)
        log_l = model.log_likelihood(scan, pose)

        stamp = self.now_msg()
        self.expected_pub.publish(
            Convert.scan_msg(
                Scan(scan.angles, z_e, scan.max_range), stamp, msg.header.frame_id
            )
        )
        self.marker_pub.publish(self._markers(scan, pose, z_e, p_beam, log_l, stamp))

    def _markers(
        self,
        scan: Scan,
        pose: Pose2D,
        z_e: np.ndarray,
        p_beam: np.ndarray,
        log_l: float,
        stamp,
    ) -> MarkerArray:
        mk = MarkerMaker(self.MAP_FRAME, stamp)
        origin = (pose.x, pose.y)
        measured = [
            self._endpoint(pose, a, z)
            for a, z in zip(scan.angles, scan.ranges, strict=True)
        ]
        expected = [
            self._endpoint(pose, a, z) for a, z in zip(scan.angles, z_e, strict=True)
        ]

        markers: list[Marker] = [
            mk.delete_all(),
            mk.lines(
                "expected", [(origin, e) for e in expected], GREEN, width=0.05, z=0.08
            ),
            mk.lines(
                "measured", [(origin, m) for m in measured], RED, width=0.025, z=0.12
            ),
            mk.spheres("measured_ends", measured, RED, size=0.12, z=0.12),
            mk.text(
                "summary",
                0,
                (pose.x, pose.y + 0.6),
                f"{scan.num_beams} beams   log p(z|x,m) = {log_l:.1f}",
                size=0.22,
            ),
        ]
        if scan.num_beams <= self.MAX_LABELLED_BEAMS:
            for k, (end, zm, ze, p) in enumerate(
                zip(measured, scan.ranges, z_e, p_beam, strict=True)
            ):
                label = f"B{k + 1}: z_m {zm:.2f}  z_e {ze:.2f}\nerror {zm - ze:+.2f}  p {p:.2f}"
                markers.append(
                    mk.text("beam_values", k, end, label, size=0.14, rgba=WHITE, z=0.45)
                )
        return MarkerArray(markers=markers)

    @staticmethod
    def _endpoint(pose: Pose2D, angle: float, rng: float) -> tuple[float, float]:
        a = pose.theta + angle
        return pose.x + rng * math.cos(a), pose.y + rng * math.sin(a)
