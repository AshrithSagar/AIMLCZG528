"""Small helpers shared by the nodes: a base node class, message conversions, RViz markers, paths."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as PathMsg
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker

from ..models import Pose2D, Scan, WarehouseMap

RGBA = tuple[float, float, float, float]


class Heatmap:
    """A colour for a value in [0, 1]: dark purple (unlikely) -> red -> yellow (likely)."""

    STOPS: tuple[tuple[float, float, float], ...] = (
        (0.15, 0.05, 0.35),
        (0.85, 0.20, 0.25),
        (1.0, 0.95, 0.25),
    )

    @classmethod
    def rgba(cls, value: float, alpha: float = 0.85) -> RGBA:
        # sqrt: the probabilities are very peaked; this keeps the "fairly likely" cells visible too
        t = math.sqrt(min(max(value, 0.0), 1.0)) * (len(cls.STOPS) - 1)
        i = min(int(t), len(cls.STOPS) - 2)
        lo, hi, f = cls.STOPS[i], cls.STOPS[i + 1], t - i
        r, g, b = (a + (b_ - a) * f for a, b_ in zip(lo, hi, strict=True))
        return (r, g, b, alpha)


class QoS:
    @staticmethod
    def latched() -> QoSProfile:
        """Late subscribers (e.g. RViz started later) still get the last message: used for the map."""
        return QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

    @staticmethod
    def sensor() -> QoSProfile:
        """Best effort, like real sensor drivers."""
        return QoSProfile(depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT)


class WarehouseNode(Node):
    """Base class: every node in this package knows the map and the start pose."""

    MAP_FRAME = "map"
    BASE_FRAME = "base_link"

    def __init__(self, name: str) -> None:
        super().__init__(name)
        default_map = (
            Path(get_package_share_directory("warehouse_description"))
            / "config"
            / "warehouse.yaml"
        )
        self.world = WarehouseMap.from_yaml(self.param("map_file", str(default_map)))
        self.start_pose = Pose2D(
            self.param("start_x", 1.5),
            self.param("start_y", 1.2),
            self.param("start_theta", 0.0),
        )

    def param(self, name: str, default: Any) -> Any:
        """Declare a parameter (once) and return its current value. Calling it again picks up `ros2 param set`."""
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def now_msg(self):
        return self.get_clock().now().to_msg()

    @classmethod
    def main(cls) -> None:
        import rclpy

        rclpy.init()
        node = cls()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


class Convert:
    """Between our model types and ROS messages."""

    @staticmethod
    def quaternion(theta: float) -> Quaternion:
        return Quaternion(x=0.0, y=0.0, z=math.sin(theta / 2), w=math.cos(theta / 2))

    @staticmethod
    def yaw(q: Quaternion) -> float:
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    @classmethod
    def pose_msg(cls, p: Pose2D, z: float = 0.0) -> Pose:
        msg = Pose()
        msg.position.x, msg.position.y, msg.position.z = float(p.x), float(p.y), z
        msg.orientation = cls.quaternion(p.theta)
        return msg

    @classmethod
    def pose2d(cls, msg: Odometry) -> Pose2D:
        p = msg.pose.pose
        return Pose2D(p.position.x, p.position.y, cls.yaw(p.orientation))

    @classmethod
    def odometry(cls, p: Pose2D, stamp, frame: str, child: str) -> Odometry:
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id, msg.child_frame_id = stamp, frame, child
        msg.pose.pose = cls.pose_msg(p)
        return msg

    @staticmethod
    def scan(msg: LaserScan) -> Scan:
        angles = msg.angle_min + msg.angle_increment * np.arange(len(msg.ranges))
        ranges = np.nan_to_num(
            np.asarray(msg.ranges, dtype=float), posinf=msg.range_max, nan=msg.range_max
        )
        return Scan(angles, np.clip(ranges, 0.0, msg.range_max), float(msg.range_max))

    @staticmethod
    def scan_msg(scan: Scan, stamp, frame: str) -> LaserScan:
        msg = LaserScan()
        msg.header.stamp, msg.header.frame_id = stamp, frame
        a = scan.angles
        msg.angle_min, msg.angle_max = float(a[0]), float(a[-1])
        msg.angle_increment = float(a[1] - a[0]) if len(a) > 1 else 0.0
        msg.range_min, msg.range_max = 0.0, float(scan.max_range)
        msg.ranges = [float(r) for r in scan.ranges]
        return msg

    @staticmethod
    def occupancy_grid(
        world: WarehouseMap, resolution: float, stamp, frame: str
    ) -> OccupancyGrid:
        grid = world.occupancy(resolution)
        msg = OccupancyGrid()
        msg.header.stamp, msg.header.frame_id = stamp, frame
        msg.info.resolution = float(resolution)
        msg.info.height, msg.info.width = grid.shape
        msg.info.origin.orientation.w = 1.0
        msg.data = [100 if cell else 0 for cell in grid.ravel()]
        return msg


class MarkerMaker:
    """Builds RViz markers in one frame, so the nodes only say *what* to draw."""

    def __init__(self, frame: str, stamp) -> None:
        self.frame, self.stamp = frame, stamp

    def _marker(self, ns: str, mid: int, kind: int, rgba: RGBA, scale: float) -> Marker:
        m = Marker()
        m.header.frame_id, m.header.stamp = self.frame, self.stamp
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def lines(
        self,
        ns: str,
        segments: list[tuple[tuple[float, float], tuple[float, float]]],
        rgba: RGBA,
        width: float = 0.03,
        z: float = 0.1,
    ) -> Marker:
        m = self._marker(ns, 0, Marker.LINE_LIST, rgba, width)
        for a, b in segments:
            m.points += [
                Point(x=float(a[0]), y=float(a[1]), z=z),
                Point(x=float(b[0]), y=float(b[1]), z=z),
            ]
        return m

    def spheres(
        self,
        ns: str,
        points: list[tuple[float, float]],
        rgba: RGBA,
        size: float = 0.1,
        z: float = 0.1,
    ) -> Marker:
        m = self._marker(ns, 0, Marker.SPHERE_LIST, rgba, size)
        m.points = [Point(x=float(x), y=float(y), z=z) for x, y in points]
        return m

    def arrow(
        self,
        ns: str,
        mid: int,
        pose: Pose2D,
        rgba: RGBA,
        length: float = 0.4,
        width: float = 0.06,
        z: float = 0.15,
    ) -> Marker:
        m = self._marker(ns, mid, Marker.ARROW, rgba, width)
        m.scale.x, m.scale.y, m.scale.z = length, width, width
        m.pose = Convert.pose_msg(pose, z=z)
        return m

    def text(
        self,
        ns: str,
        mid: int,
        xy: tuple[float, float],
        text: str,
        size: float = 0.18,
        rgba: RGBA = (1.0, 1.0, 1.0, 1.0),
        z: float = 0.6,
    ) -> Marker:
        m = self._marker(ns, mid, Marker.TEXT_VIEW_FACING, rgba, size)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (
            float(xy[0]),
            float(xy[1]),
            z,
        )
        m.text = text
        return m

    def box(
        self,
        ns: str,
        mid: int,
        x: float,
        y: float,
        sx: float,
        sy: float,
        height: float,
        rgba: RGBA,
    ) -> Marker:
        m = self._marker(ns, mid, Marker.CUBE, rgba, 1.0)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (
            float(x),
            float(y),
            height / 2,
        )
        m.scale.x, m.scale.y, m.scale.z = float(sx), float(sy), height
        return m

    def delete_all(self) -> Marker:
        m = Marker()
        m.header.frame_id, m.header.stamp = self.frame, self.stamp
        m.action = Marker.DELETEALL
        return m


class PathTrail:
    """Keeps the last poses as a nav_msgs/Path, for drawing a trajectory in RViz."""

    def __init__(
        self, frame: str, max_length: int = 2000, min_step: float = 0.02
    ) -> None:
        self.msg = PathMsg()
        self.msg.header.frame_id = frame
        self.max_length, self.min_step = max_length, min_step
        self._last: Pose2D | None = None

    def add(self, pose: Pose2D, stamp) -> PathMsg:
        if self._last is None or pose.distance_to(self._last) >= self.min_step:
            ps = PoseStamped()
            ps.header.frame_id, ps.header.stamp = self.msg.header.frame_id, stamp
            ps.pose = Convert.pose_msg(pose)
            self.msg.poses = [*self.msg.poses, ps][-self.max_length :]
            self._last = pose
        self.msg.header.stamp = stamp
        return self.msg
