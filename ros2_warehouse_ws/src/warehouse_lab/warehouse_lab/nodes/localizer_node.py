"""
localizer_node: motion model + sensor model = localisation (W1, part 2).

It keeps two estimates of the robot's pose, both starting at the start pose:

    dead reckoning   motion model only: x_t = predict(x_{t-1}, u_t). Errors pile up: drift.
    estimate         the same prediction, then corrected with every scan:
                       1. a few candidate poses around the prediction (hypotheses H1, H2, H3, ...)
                       2. score each with the sensor model, p(z | x_i, m), and normalise to probabilities
                       3. keep the most likely one

It never looks at the true pose; /ground_truth/odom is only drawn for comparison.

  sub  /cmd_vel or /odom, /scan, /ground_truth/odom (display only)
  pub  /localizer/pose                    geometry_msgs/PoseStamped
       /localizer/path/{truth,dead_reckoning,estimate}   nav_msgs/Path
       /localizer/markers                 MarkerArray   candidates with their probabilities, errors as text
  srv  /localizer/reset                   std_srvs/Trigger   restart both estimates at the true pose

  ros2 param set /localizer_node correct false      switch the sensor correction off (dead reckoning only)
  ros2 param set /localizer_node num_candidates 9   more hypotheses

W2: candidates := grid uses a size x size grid of candidates instead of random ones, of size `grid_size`.
With wait_for_grid_size := true, each scan waits for a size on /grid_size (std_msgs/Int32, from the ML
recommender) before correcting:   /scan -> grid_recommender_node -> /grid_size -> localizer_node.
"""

from __future__ import annotations

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as PathMsg
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from ..models import (
    BeamModel,
    BeamModelParams,
    BestPoseLocalizer,
    CandidateGenerator,
    GridCandidates,
    Hypothesis,
    MotionModel,
    OdometryReading,
    Pose2D,
    RandomCandidates,
    VelocityCommand,
)
from .motion_input import MotionInput
from .ros_tools import QoS, Convert, MarkerMaker, PathTrail, WarehouseNode

GREEN, YELLOW, WHITE = (0.2, 0.9, 0.3, 1.0), (1.0, 0.85, 0.2, 0.8), (1.0, 1.0, 1.0, 1.0)


class LocalizerNode(WarehouseNode):
    def __init__(self) -> None:
        super().__init__("localizer_node")
        self.rng = np.random.default_rng(self.param("seed", 0))
        self.truth = self.start_pose
        self.hypotheses: list[Hypothesis] = []
        self._reset_to(self.start_pose.offset(self.param("initial_offset_x", 0.0), 0.0, 0.0))

        kind = self.param("motion_model", "odometry")
        self.input = MotionInput.create(self, kind, self._on_control, noise_scale=0.0)
        self.create_subscription(LaserScan, "/scan", self._on_scan, QoS.sensor())
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_truth, 10)
        self.create_subscription(Int32, "/grid_size", self._on_grid_size, 10)
        self.grid_size_from_topic: int | None = None
        self.waiting_scan: LaserScan | None = None
        self.pose_pub = self.create_publisher(PoseStamped, "/localizer/pose", 10)
        self.path_pubs = {
            name: self.create_publisher(PathMsg, f"/localizer/path/{name}", 10)
            for name in ("truth", "dead_reckoning", "estimate")
        }
        self.marker_pub = self.create_publisher(MarkerArray, "/localizer/markers", 10)
        self.create_service(Trigger, "/localizer/reset", self._on_reset)
        self.get_logger().info(
            f"Localizer: {kind} motion model + beam model, {self.param('candidates', 'random')} candidates"
        )

    # ----- the pieces, rebuilt from parameters so `ros2 param set` works live ----------
    def _candidates(self) -> CandidateGenerator:
        if self.param("candidates", "random") == "grid":
            return GridCandidates(self.grid_size, self.param("grid_spacing", 0.10))
        return RandomCandidates(
            self.param("num_candidates", 3),
            self.param("candidate_sigma_xy", 0.10),
            self.param("candidate_sigma_theta", 0.05),
        )

    @property
    def grid_size(self) -> int:
        return self.grid_size_from_topic or self.param("grid_size", 3)

    def _localizer(self) -> BestPoseLocalizer:
        return BestPoseLocalizer(BeamModel(self.world, BeamModelParams(sigma_hit=self.param("sigma_hit", 0.10))))

    # ----- callbacks ------------------------------------------------------------------
    def _reset_to(self, pose: Pose2D) -> None:
        self.dead_reckoning = self.estimate = pose
        self.trails = {name: PathTrail(self.MAP_FRAME) for name in ("truth", "dead_reckoning", "estimate")}

    def _on_reset(self, _request: Trigger.Request, response: Trigger.Response) -> Trigger.Response:
        self._reset_to(self.truth)
        response.success, response.message = True, f"estimates reset to {self.truth}"
        return response

    def _on_truth(self, msg: Odometry) -> None:
        self.truth = Convert.pose2d(msg)

    def _on_grid_size(self, msg: Int32) -> None:
        self.grid_size_from_topic = int(msg.data)
        if self.waiting_scan is not None:  # the recommendation for this scan has arrived: correct now
            self._correct(self.waiting_scan)
            self.waiting_scan = None

    def _on_control(self, model: MotionModel, u: VelocityCommand | OdometryReading) -> None:
        """Prediction step: move both estimates with the (noise-free) motion model."""
        self.dead_reckoning = model.predict(self.dead_reckoning, u)
        self.estimate = model.predict(self.estimate, u)
        self._publish()

    def _on_scan(self, msg: LaserScan) -> None:
        if not self.param("correct", True):
            self.hypotheses = []
        elif self.param("wait_for_grid_size", False):
            self.waiting_scan = msg  # corrected in _on_grid_size
        else:
            self._correct(msg)

    def _correct(self, msg: LaserScan) -> None:
        """Correction step: among a few candidates around the estimate, keep the most likely one."""
        localizer = self._localizer()
        self.hypotheses = localizer.evaluate(Convert.scan(msg), self._candidates().generate(self.estimate, self.rng))
        self.estimate = localizer.best(self.hypotheses).pose
        self._publish()

    # ----- output -----------------------------------------------------------------------
    def _publish(self) -> None:
        stamp = self.now_msg()
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = self.MAP_FRAME, stamp
        pose.pose = Convert.pose_msg(self.estimate)
        self.pose_pub.publish(pose)
        for name, p in (("truth", self.truth), ("dead_reckoning", self.dead_reckoning), ("estimate", self.estimate)):
            self.path_pubs[name].publish(self.trails[name].add(p, stamp))
        self.marker_pub.publish(self._markers(stamp))

    def _markers(self, stamp) -> MarkerArray:
        mk = MarkerMaker(self.MAP_FRAME, stamp)
        err_dr, err_est = self.truth.distance_to(self.dead_reckoning), self.truth.distance_to(self.estimate)
        markers: list[Marker] = [
            mk.delete_all(),
            mk.text(
                "errors",
                0,
                (self.truth.x, self.truth.y - 0.7),
                f"error: dead reckoning {err_dr:.2f} m | with sensor {err_est:.2f} m{self._grid_label()}",
                size=0.2,
            ),
        ]
        if self.hypotheses:
            best = BestPoseLocalizer.best(self.hypotheses)
            for i, h in enumerate(self.hypotheses):
                colour = GREEN if h is best else YELLOW
                markers.append(
                    mk.arrow("candidates", i, h.pose, colour, length=0.35 if len(self.hypotheses) <= 9 else 0.12)
                )
                if len(self.hypotheses) <= 9:
                    markers.append(
                        mk.text(
                            "probabilities",
                            i,
                            (h.pose.x, h.pose.y),
                            f"H{i + 1} {h.probability:.2f}",
                            size=0.13,
                            rgba=WHITE,
                            z=0.35 + 0.15 * i,
                        )
                    )
        return MarkerArray(markers=markers)

    def _grid_label(self) -> str:
        if self.param("candidates", "random") != "grid":
            return ""
        source = "ML" if self.grid_size_from_topic else "fixed"
        return f"\ngrid {self.grid_size}x{self.grid_size} ({source})"
