"""
robot_tf_node: places the robot in RViz at its true pose.

  sub  /ground_truth/odom   nav_msgs/Odometry
  TF   map -> base_link

The same node works with our simulator and with Gazebo, because both publish /ground_truth/odom.
"""

from __future__ import annotations

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster

from .ros_tools import WarehouseNode


class RobotTfNode(WarehouseNode):
    def __init__(self) -> None:
        super().__init__("robot_tf_node")
        self.broadcaster = TransformBroadcaster(self)
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_truth, 10)

    def _on_truth(self, msg: Odometry) -> None:
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = (
            msg.header.stamp,
            self.MAP_FRAME,
            self.BASE_FRAME,
        )
        p = msg.pose.pose
        t.transform.translation.x, t.transform.translation.y = (
            p.position.x,
            p.position.y,
        )
        t.transform.rotation = p.orientation
        self.broadcaster.sendTransform(t)
