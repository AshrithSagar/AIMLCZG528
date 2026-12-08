"""
simulator_node: a tiny 2-D simulator of the warehouse robot (no physics, no GPU needed).

  sub  /cmd_vel              geometry_msgs/Twist      drive commands (teleop, patrol_node, ...)
  pub  /ground_truth/odom    nav_msgs/Odometry        where the robot REALLY is (only a simulator knows this)
       /odom                 nav_msgs/Odometry        where the robot's wheel odometry THINKS it is (can drift)
       /scan                 sensor_msgs/LaserScan    a few noisy range beams
       /map                  nav_msgs/OccupancyGrid   the warehouse (latched)
       /map/obstacles        visualization_msgs/MarkerArray   shelves and walls as 3-D boxes (latched)

Parameters can be changed while it runs, e.g.
  ros2 param set /simulator_node num_beams 9          more beams
  ros2 param set /simulator_node range_noise 0.2      a noisier sensor
  ros2 param set /simulator_node odom_noise 0.2       odometry starts to drift (random)
  ros2 param set /simulator_node odom_turn_bias 0.05  odometry thinks it turns 5 % more than it does (systematic)
  ros2 param set /simulator_node slip_rate 0.2        wheel slips: sudden odometry jumps, ~0.2 per second (W2)
"""

from __future__ import annotations

import math
import time

import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import MarkerArray

from ..models import (
    LidarConfig,
    Pose2D,
    SimulatedLidar,
    VelocityCommand,
    VelocityMotionModel,
)
from .ros_tools import QoS, Convert, MarkerMaker, WarehouseNode


class SimulatorNode(WarehouseNode):
    ROBOT_RADIUS = 0.2  # m, for collisions
    CMD_TIMEOUT = 0.5  # s without /cmd_vel -> stop

    def __init__(self) -> None:
        super().__init__("simulator_node")
        self.rng = np.random.default_rng(self.param("seed", 0))
        self.true_pose = self.start_pose
        self.odom_pose = self.start_pose  # odometry starts where the robot starts
        self.cmd = Twist()
        self.last_cmd_time = 0.0
        self.perfect = VelocityMotionModel()  # used noise-free for the real motion

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.truth_pub = self.create_publisher(Odometry, "/ground_truth/odom", 10)
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.scan_pub = self.create_publisher(LaserScan, "/scan", QoS.sensor())
        self.map_pub = self.create_publisher(OccupancyGrid, "/map", QoS.latched())
        self.obstacles_pub = self.create_publisher(
            MarkerArray, "/map/obstacles", QoS.latched()
        )

        self.dt = 1.0 / self.param("rate_hz", 20.0)
        self.create_timer(self.dt, self._step)
        self.create_timer(1.0 / self.param("scan_rate_hz", 5.0), self._publish_scan)
        self._publish_map()
        self.get_logger().info(f"Robot starts at {self.start_pose}")

    def _on_cmd(self, msg: Twist) -> None:
        self.cmd, self.last_cmd_time = msg, time.monotonic()

    # ----- motion --------------------------------------------------------------------
    def _step(self) -> None:
        fresh = time.monotonic() - self.last_cmd_time < self.CMD_TIMEOUT
        v, w = (self.cmd.linear.x, self.cmd.angular.z) if fresh else (0.0, 0.0)
        u = VelocityCommand(v, w, self.dt)

        # the real motion: exactly as commanded, unless it would drive into an obstacle
        nxt = self.perfect.predict(self.true_pose, u)
        if self.world.is_free(nxt.x, nxt.y, clearance=self.ROBOT_RADIUS):
            self.true_pose = nxt
        else:
            u = VelocityCommand(
                0.0, 0.0, self.dt
            )  # bumped into something: the wheels stop too

        # what odometry reports: the same motion, seen through imperfect wheels
        self.odom_pose = self._odometry_model().sample(
            self.odom_pose,
            VelocityCommand(u.v, u.w * (1.0 + self.param("odom_turn_bias", 0.0)), u.dt),
            self.rng,
        )
        slip_rate = self.param("slip_rate", 0.0)
        if slip_rate > 0 and u.v and self.rng.random() < slip_rate * self.dt:
            self.odom_pose = self._slip(self.odom_pose)

        stamp = self.now_msg()
        self.truth_pub.publish(
            Convert.odometry(self.true_pose, stamp, self.MAP_FRAME, self.BASE_FRAME)
        )
        self.odom_pub.publish(
            Convert.odometry(self.odom_pose, stamp, self.MAP_FRAME, self.BASE_FRAME)
        )

    def _slip(self, pose: Pose2D) -> Pose2D:
        """A wheel slips: odometry suddenly believes the robot is somewhere else (a jump of `slip_size` m)."""
        size, direction = (
            self.param("slip_size", 0.3),
            self.rng.uniform(-math.pi, math.pi),
        )
        return pose.offset(
            size * math.cos(direction),
            size * math.sin(direction),
            self.rng.normal(0.0, 0.05),
        )

    def _odometry_model(self) -> VelocityMotionModel:
        k = self.param("odom_noise", 0.0)  # 0 = perfect odometry
        return VelocityMotionModel((k, k / 10, k / 10, k, k / 10, k / 10))

    # ----- sensing -------------------------------------------------------------------
    def _publish_scan(self) -> None:
        lidar = SimulatedLidar(
            self.world,
            LidarConfig(
                num_beams=self.param("num_beams", 3),
                fov_deg=self.param("fov_deg", 90.0),
                max_range=self.param("max_range", 10.0),
                noise_std=self.param("range_noise", 0.05),
            ),
        )
        scan = lidar.measure(self.true_pose, self.rng)
        self.scan_pub.publish(Convert.scan_msg(scan, self.now_msg(), self.BASE_FRAME))

    def _publish_map(self) -> None:
        stamp = self.now_msg()
        self.map_pub.publish(
            Convert.occupancy_grid(self.world, 0.05, stamp, self.MAP_FRAME)
        )
        mk = MarkerMaker(self.MAP_FRAME, stamp)
        self.obstacles_pub.publish(
            MarkerArray(
                markers=[
                    mk.box(
                        "obstacles",
                        i,
                        b.x,
                        b.y,
                        b.size_x,
                        b.size_y,
                        0.2 if b.name.startswith("wall") else 1.0,
                        (0.5, 0.5, 0.5, 0.6)
                        if b.name.startswith("wall")
                        else (0.85, 0.55, 0.2, 0.9),
                    )
                    for i, b in enumerate(self.world.boxes)
                ]
            )
        )
