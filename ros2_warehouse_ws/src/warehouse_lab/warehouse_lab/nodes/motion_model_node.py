"""
motion_model_node: what a motion model alone predicts (W1, part 2).

A cloud of particles starts at the robot's start pose. For every control u, each particle moves
to a random pose drawn from p(x_t | u_t, x_{t-1}). With no sensor to correct it, the cloud spreads:
the longer the robot drives on motion alone, the less sure it can be where it is.

  sub  /cmd_vel  or  /odom             (depends on motion_model)
  pub  /motion_model/particles         geometry_msgs/PoseArray   the cloud
       /motion_model/path              nav_msgs/Path             the noise-free prediction
  srv  /motion_model/reset             std_srvs/Trigger          start again from the robot's true pose

  ros2 launch warehouse_lab motion_model.launch.py motion_model:=velocity     (or odometry)
"""

from __future__ import annotations

import numpy as np
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as PathMsg
from std_srvs.srv import Trigger

from ..models import MotionModel, OdometryReading, Pose2D, VelocityCommand
from .motion_input import MotionInput
from .ros_tools import Convert, PathTrail, WarehouseNode


class MotionModelNode(WarehouseNode):
    def __init__(self) -> None:
        super().__init__("motion_model_node")
        self.rng = np.random.default_rng(self.param("seed", 0))
        self.num_particles = self.param("num_particles", 200)
        self.truth = self.start_pose
        self._reset_to(self.start_pose)

        kind = self.param("motion_model", "velocity")
        self.input = MotionInput.create(
            self, kind, self._on_control, self.param("noise_scale", 1.0)
        )
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_truth, 10)
        self.particles_pub = self.create_publisher(
            PoseArray, "/motion_model/particles", 10
        )
        self.path_pub = self.create_publisher(PathMsg, "/motion_model/path", 10)
        self.create_service(Trigger, "/motion_model/reset", self._on_reset)
        self.get_logger().info(
            f"Motion model: {kind} (controls from {self.input.topic}), {self.num_particles} particles"
        )

    def _reset_to(self, pose: Pose2D) -> None:
        self.particles = [pose] * self.num_particles
        self.prediction = pose
        self.trail = PathTrail(self.MAP_FRAME)

    def _on_truth(self, msg: Odometry) -> None:
        self.truth = Convert.pose2d(msg)

    def _on_reset(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._reset_to(self.truth)
        response.success, response.message = True, f"particles reset to {self.truth}"
        return response

    def _on_control(
        self, model: MotionModel, u: VelocityCommand | OdometryReading
    ) -> None:
        self.particles = [model.sample(p, u, self.rng) for p in self.particles]
        self.prediction = model.predict(self.prediction, u)

        stamp = self.now_msg()
        cloud = PoseArray()
        cloud.header.frame_id, cloud.header.stamp = self.MAP_FRAME, stamp
        cloud.poses = [Convert.pose_msg(p) for p in self.particles]
        self.particles_pub.publish(cloud)
        self.path_pub.publish(self.trail.add(self.prediction, stamp))
