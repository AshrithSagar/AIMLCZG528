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
  pub  localizer/pose                     geometry_msgs/PoseStamped
       localizer/path/{truth,dead_reckoning,estimate}    nav_msgs/Path
       localizer/markers                  MarkerArray   candidates with their probabilities, errors as text
  srv  localizer/reset                    std_srvs/Trigger   restart both estimates at the true pose

Its own topics are relative: with no namespace they are /localizer/..., and two localizers can run side by side
in namespaces, e.g. /fixed/localizer/... and /ml/localizer/... (warehouse_ml compare_localization.launch.py).

  ros2 param set /localizer_node correct false      switch the sensor correction off (dead reckoning only)
  ros2 param set /localizer_node num_candidates 9   more hypotheses

W2: candidates := grid uses a size x size grid of candidates instead of random ones, of size `grid_size`.
In RViz, each grid cell is coloured by how likely the robot is to be there (dark: unlikely, yellow: likely).
With wait_for_grid_size := true, each scan waits for a size on grid_size (std_msgs/Int32, from the ML
recommender) before correcting:   /scan -> grid_recommender_node -> grid_size -> localizer_node.
`label` (e.g. "with ML") is written in front of the error text, `text_offset` moves that text (m).
`show_grid := false` hides the cells (when two localizers share one RViz).

What the grid shows (W2), all switchable live with `ros2 param set /localizer_node <name> <value>`:
    show_grid       true    coloured cells: p(robot in this cell), its 3 headings added up
    show_top        3       the most likely hypotheses: #1 green, #2 and #3 orange (fainter), listed beside the grid
    show_headings   false   every hypothesis as a small arrow (7x7 grid: 147 arrows, 3 per cell), coloured by p
    print_grid      false   every probability in the terminal, one table per heading, and the top hypotheses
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
    GridSummary,
    Hypothesis,
    MotionModel,
    OdometryReading,
    Pose2D,
    RandomCandidates,
    VelocityCommand,
)
from .motion_input import MotionInput
from .ros_tools import Convert, Heatmap, MarkerMaker, PathTrail, QoS, WarehouseNode

GREEN, YELLOW, WHITE = (0.2, 0.9, 0.3, 1.0), (1.0, 0.85, 0.2, 0.8), (1.0, 1.0, 1.0, 1.0)
TOP_COLOURS = {
    1: GREEN,
    2: (1.0, 0.55, 0.1, 0.9),
    3: (1.0, 0.55, 0.1, 0.55),
}  # #4 and on: like #3


class LocalizerNode(WarehouseNode):
    CELLS_Z = 0.6  # m, height of the grid cells in RViz

    def __init__(self) -> None:
        super().__init__("localizer_node")
        self.rng = np.random.default_rng(self.param("seed", 0))
        self.truth = self.start_pose
        self.hypotheses: list[Hypothesis] = []
        self.generator: CandidateGenerator | None = (
            None  # the one that made self.hypotheses
        )
        self._reset_to(
            self.start_pose.offset(self.param("initial_offset_x", 0.0), 0.0, 0.0)
        )

        kind = self.param("motion_model", "odometry")
        self.input = MotionInput.create(self, kind, self._on_control, noise_scale=0.0)
        self.create_subscription(LaserScan, "/scan", self._on_scan, QoS.sensor())
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_truth, 10)
        self.create_subscription(Int32, "grid_size", self._on_grid_size, 10)
        self.grid_size_from_topic: int | None = None
        self.waiting_scan: LaserScan | None = None
        self.scans_corrected, self.candidates_scored = (
            0,
            0,
        )  # for "candidates per scan" in RViz
        self.logged_grid_size = 0  # the grid size last printed in the terminal
        self.pose_pub = self.create_publisher(PoseStamped, "localizer/pose", 10)
        self.path_pubs = {
            name: self.create_publisher(PathMsg, f"localizer/path/{name}", 10)
            for name in ("truth", "dead_reckoning", "estimate")
        }
        self.marker_pub = self.create_publisher(MarkerArray, "localizer/markers", 10)
        self.create_service(Trigger, "localizer/reset", self._on_reset)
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
        return BestPoseLocalizer(
            BeamModel(
                self.world, BeamModelParams(sigma_hit=self.param("sigma_hit", 0.10))
            )
        )

    # ----- callbacks ------------------------------------------------------------------
    def _reset_to(self, pose: Pose2D) -> None:
        self.dead_reckoning = self.estimate = pose
        self.trails = {
            name: PathTrail(self.MAP_FRAME)
            for name in ("truth", "dead_reckoning", "estimate")
        }

    def _on_reset(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._reset_to(self.truth)
        response.success, response.message = True, f"estimates reset to {self.truth}"
        return response

    def _on_truth(self, msg: Odometry) -> None:
        self.truth = Convert.pose2d(msg)

    def _on_grid_size(self, msg: Int32) -> None:
        self.grid_size_from_topic = int(msg.data)
        if (
            self.waiting_scan is not None
        ):  # the recommendation for this scan has arrived: correct now
            self._correct(self.waiting_scan)
            self.waiting_scan = None

    def _on_control(
        self, model: MotionModel, u: VelocityCommand | OdometryReading
    ) -> None:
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
        self.generator = self._candidates()
        self.hypotheses = localizer.evaluate(
            Convert.scan(msg), self.generator.generate(self.estimate, self.rng)
        )
        self.estimate = localizer.best(self.hypotheses).pose
        self.scans_corrected += 1
        self.candidates_scored += len(self.hypotheses)
        self._log_grid_size()
        self._print_grid()
        self._publish()

    def _summary(self) -> GridSummary | None:
        """The last scored grid, organised by cell / heading (None unless the candidates were a grid)."""
        if self.hypotheses and isinstance(self.generator, GridCandidates):
            return GridSummary(self.hypotheses, self.generator)
        return None

    def _print_grid(self) -> None:
        """With print_grid := true: every probability of this scan's grid, and the top hypotheses."""
        summary = self._summary()
        if summary is None or not self.param("print_grid", False):
            return
        top = summary.top(max(self.param("show_top", 3), 1))
        self.get_logger().info(
            "\n" + summary.table() + "\n" + "\n".join(r.describe() for r in top)
        )

    def _log_grid_size(self) -> None:
        """Print the number of hypotheses whenever the grid size changes (ML, `ros2 param set`, or at start)."""
        size = self.grid_size
        if (
            self.param("candidates", "random") != "grid"
            or size == self.logged_grid_size
        ):
            return
        source = "ML" if self.grid_size_from_topic else "fixed"
        self.get_logger().info(
            f"grid {size}x{size} ({source}): {len(self.hypotheses)} hypotheses = {size}x{size} positions x 3 headings"
        )
        self.logged_grid_size = size

    # ----- output -----------------------------------------------------------------------
    def _publish(self) -> None:
        stamp = self.now_msg()
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = self.MAP_FRAME, stamp
        pose.pose = Convert.pose_msg(self.estimate)
        self.pose_pub.publish(pose)
        for name, p in (
            ("truth", self.truth),
            ("dead_reckoning", self.dead_reckoning),
            ("estimate", self.estimate),
        ):
            self.path_pubs[name].publish(self.trails[name].add(p, stamp))
        self.marker_pub.publish(self._markers(stamp))

    def _markers(self, stamp) -> MarkerArray:
        mk = MarkerMaker(self.MAP_FRAME, stamp)
        err_dr, err_est = (
            self.truth.distance_to(self.dead_reckoning),
            self.truth.distance_to(self.estimate),
        )
        label = self.param("label", "")
        text = (
            f"{label}: error {err_est:.2f} m{self._grid_label()}"
            if label
            else f"error: dead reckoning {err_dr:.2f} m | with sensor {err_est:.2f} m{self._grid_label()}"
        )
        markers: list[Marker] = [
            mk.delete_all(),
            mk.text(
                "errors",
                0,
                (self.truth.x, self.truth.y + self.param("text_offset", -0.7)),
                text,
                size=0.2,
            ),
        ]
        summary = self._summary()
        if summary is not None:
            markers += self._grid_markers(mk, summary)
        elif self.hypotheses:
            best = BestPoseLocalizer.best(self.hypotheses)
            for i, h in enumerate(self.hypotheses):
                colour = GREEN if h is best else YELLOW
                markers.append(
                    mk.arrow(
                        "candidates",
                        i,
                        h.pose,
                        colour,
                        length=0.35 if len(self.hypotheses) <= 9 else 0.12,
                    )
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

    def _grid_markers(self, mk: MarkerMaker, summary: GridSummary) -> list[Marker]:
        """Cells, (optionally) every hypothesis as an arrow, and the top few, all drawn above the robot."""
        z = self.CELLS_Z  # above the robot, so the top-down view shows them; see-through so the robot shows too
        markers: list[Marker] = []
        if self.param("show_grid", True):
            cells = summary.cells()
            top, side = max(cells.values()), 0.9 * summary.grid.spacing
            for i, ((x, y), p) in enumerate(cells.items()):
                cell = mk.box(
                    "grid_cells",
                    i,
                    x,
                    y,
                    side,
                    side,
                    0.02,
                    Heatmap.rgba(p / top, alpha=0.7),
                )
                cell.pose.position.z = z
                markers.append(cell)
        if self.param("show_headings", False):
            best = max(h.probability for h in summary.hypotheses)
            length = 0.8 * summary.grid.spacing
            markers += [
                mk.arrow(
                    "headings",
                    i,
                    h.pose,
                    Heatmap.rgba(h.probability / best, alpha=0.95),
                    length,
                    0.012,
                    z + 0.03,
                )
                for i, h in enumerate(summary.hypotheses)
            ]
        return markers + self._top_markers(mk, summary, z + 0.06)

    def _top_markers(
        self, mk: MarkerMaker, summary: GridSummary, z: float
    ) -> list[Marker]:
        """The k most likely hypotheses: arrows with their rank, and a list beside the grid."""
        ranked = summary.top(self.param("show_top", 3))
        if not ranked:
            return []
        markers: list[Marker] = []
        for r in ranked:
            colour = TOP_COLOURS.get(r.rank, TOP_COLOURS[3])
            length = 0.35 if r.rank == 1 else 0.25
            markers.append(
                mk.arrow(
                    "top",
                    r.rank,
                    r.hypothesis.pose,
                    colour,
                    length,
                    0.04,
                    z + 0.01 * r.rank,
                )
            )
            markers.append(
                mk.text(
                    "top_rank",
                    r.rank,
                    (r.hypothesis.pose.x, r.hypothesis.pose.y),
                    f"#{r.rank}",
                    size=0.1,
                    rgba=colour[:3] + (1.0,),
                    z=z + 0.15 + 0.1 * r.rank,
                )
            )
        reach = (summary.grid.size // 2) * summary.grid.spacing
        c = summary.centre
        markers.append(
            mk.text(
                "top_list",
                0,
                (c.x + reach + 0.9, c.y),
                "\n".join(r.describe() for r in ranked),
                size=0.11,
                rgba=WHITE,
                z=z + 0.4,
            )
        )
        return markers

    def _grid_label(self) -> str:
        if self.param("candidates", "random") != "grid":
            return ""
        source = "ML" if self.grid_size_from_topic else "fixed"
        per_scan = self.candidates_scored / max(self.scans_corrected, 1)
        return f"\ngrid {self.grid_size}x{self.grid_size} ({source}), {per_scan:.0f} candidates/scan on average"
