"""
grid_recommender_node: the trained ML model, running inside ROS (W2).

For every scan, it builds the same features the model was trained on, asks the model for a grid size,
and publishes it. The localizer (with candidates := grid) uses that size for its next correction.

  sub  /scan                 sensor_msgs/LaserScan
       /odom                 nav_msgs/Odometry          how far / how much the robot moved since the last scan
       localizer/pose        geometry_msgs/PoseStamped  the current estimate
  pub  grid_size             std_msgs/Int32             3, 5 or 7

  localizer/pose and grid_size are relative, so it pairs with the localizer in the same namespace.

  param model_path           the model file from train_grid_model. If it doesn't exist yet,
                             the node trains one from the dataset shipped with the package, and saves it there.
"""

from __future__ import annotations

from pathlib import Path

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int32

from warehouse_lab.models import Angle, BeamModel, Pose2D
from warehouse_lab.nodes.ros_tools import QoS, Convert, WarehouseNode

from ..features import GridFeatures
from ..recommender import GridRecommender
from ..trainer import GridModelFile


class GridRecommenderNode(WarehouseNode):
    def __init__(self) -> None:
        super().__init__("grid_recommender_node")
        self.recommender = GridRecommender(
            self._model_file(
                Path(self.param("model_path", str(GridModelFile.DEFAULT))).expanduser()
            )
        )
        self.features = GridFeatures(BeamModel(self.world))
        self.estimate: Pose2D | None = None
        self.odom: Pose2D | None = None
        self.odom_at_last_scan: Pose2D | None = None
        self.last_size = 0

        self.create_subscription(LaserScan, "/scan", self._on_scan, QoS.sensor())
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_subscription(PoseStamped, "localizer/pose", self._on_pose, 10)
        self.size_pub = self.create_publisher(Int32, "grid_size", 10)

    def _model_file(self, path: Path) -> Path:
        if not path.exists():
            self.get_logger().info(
                f"No model at {path} yet: training one from the shipped dataset ..."
            )
            self.get_logger().info("\n" + str(GridModelFile.ensure(path)))
        self.get_logger().info(f"Using the model in {path}")
        return path

    def _on_odom(self, msg: Odometry) -> None:
        self.odom = Convert.pose2d(msg)

    def _on_pose(self, msg: PoseStamped) -> None:
        p = msg.pose
        self.estimate = Pose2D(p.position.x, p.position.y, Convert.yaw(p.orientation))

    def _on_scan(self, msg: LaserScan) -> None:
        if self.estimate is None or self.odom is None:
            return
        prev = self.odom_at_last_scan or self.odom
        moved, turned = (
            self.odom.distance_to(prev),
            Angle.wrap(self.odom.theta - prev.theta),
        )
        self.odom_at_last_scan = self.odom

        x = self.features.compute(Convert.scan(msg), self.estimate, moved, turned)
        size = self.recommender.recommend(x)
        self.size_pub.publish(Int32(data=size))
        if size != self.last_size:
            self.get_logger().info(f"grid {size}x{size}   (scan fit {x[-1]:+.2f})")
            self.last_size = size
