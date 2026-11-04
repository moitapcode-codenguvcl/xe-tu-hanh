#!/usr/bin/env python3
"""Goal Manager Node (`xe_tu_hanh/goal_manager.py`) for Step 5.

Responsibilities:
  1. Receive the robot start pose in WORLD frame (`start_x`, `start_y`, `start_yaw`) and optional
     initial goal in WORLD frame (`has_initial_goal`, `goal_world_x`, `goal_world_y`, `goal_world_yaw`).
  2. Transform the initial WORLD goal into the SLAM `map` frame using the verified relation:
       map origin in world = (start_x, start_y, start_yaw)
       p_map = R(-start_yaw) * (p_world - p_start)
  3. Subscribe to `/goal_pose` (`geometry_msgs/msg/PoseStamped`, published by RViz2 "2D Goal Pose" tool)
     to allow updating the active goal at runtime.
  4. Publish:
       - `/goal` (`geometry_msgs/msg/PoseStamped` in `map` frame, QoS Transient Local + Reliable)
       - `/goal_markers` (`visualization_msgs/msg/MarkerArray` in `map` frame: green start marker,
         red goal marker, QoS Transient Local + Reliable)
"""

import math
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


class GoalManagerNode(Node):
    """Manages start and goal poses in `world` and `map` frames and publishes `/goal` and `/goal_markers`."""

    def __init__(self) -> None:
        super().__init__('goal_manager')

        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)
        self.declare_parameter('has_initial_goal', False)
        self.declare_parameter('goal_world_x', 0.0)
        self.declare_parameter('goal_world_y', 0.0)
        self.declare_parameter('goal_world_yaw', 0.0)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('marker_rate_hz', 1.0)

        self.start_x = float(self.get_parameter('start_x').value)
        self.start_y = float(self.get_parameter('start_y').value)
        self.start_yaw = float(self.get_parameter('start_yaw').value)
        self.has_goal = bool(self.get_parameter('has_initial_goal').value)
        self.goal_world_x = float(self.get_parameter('goal_world_x').value)
        self.goal_world_y = float(self.get_parameter('goal_world_y').value)
        self.goal_world_yaw = float(self.get_parameter('goal_world_yaw').value)
        self.map_frame = str(self.get_parameter('map_frame').value)
        self.world_frame = str(self.get_parameter('world_frame').value)
        marker_rate_hz = float(self.get_parameter('marker_rate_hz').value)

        self.goal_map_x: float = 0.0
        self.goal_map_y: float = 0.0
        self.goal_map_yaw: float = 0.0

        if self.has_goal:
            self.goal_map_x, self.goal_map_y, self.goal_map_yaw = self.world_pose_to_map(
                self.goal_world_x, self.goal_world_y, self.goal_world_yaw
            )

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.pub_goal = self.create_publisher(PoseStamped, '/goal', latched_qos)
        self.pub_markers = self.create_publisher(MarkerArray, '/goal_markers', latched_qos)
        self.sub_goal_pose = self.create_subscription(
            PoseStamped, '/goal_pose', self._on_goal_pose, 10
        )

        # Publish immediately on startup so any subscriber (or late joiner) gets `/goal` and `/goal_markers`
        if self.has_goal:
            self._publish_goal()
        self._publish_markers()

        period = 1.0 / max(0.2, marker_rate_hz)
        self.timer = self.create_timer(period, self._on_timer)

        self.get_logger().info(
            f"goal_manager ready: start_world=({self.start_x:.3f}, {self.start_y:.3f}, yaw={self.start_yaw:.3f}), "
            f"has_goal={self.has_goal}"
            + (
                f", goal_world=({self.goal_world_x:.3f}, {self.goal_world_y:.3f}) -> "
                f"goal_map=({self.goal_map_x:.3f}, {self.goal_map_y:.3f})"
                if self.has_goal
                else ""
            )
        )

    def world_pose_to_map(self, wx: float, wy: float, wyaw: float = 0.0) -> Tuple[float, float, float]:
        dx = wx - self.start_x
        dy = wy - self.start_y
        c = math.cos(-self.start_yaw)
        s = math.sin(-self.start_yaw)
        mx = dx * c - dy * s
        my = dx * s + dy * c
        myaw = math.atan2(math.sin(wyaw - self.start_yaw), math.cos(wyaw - self.start_yaw))
        return mx, my, myaw

    def map_pose_to_world(self, mx: float, my: float, myaw: float = 0.0) -> Tuple[float, float, float]:
        c = math.cos(self.start_yaw)
        s = math.sin(self.start_yaw)
        wx = self.start_x + mx * c - my * s
        wy = self.start_y + mx * s + my * c
        wyaw = math.atan2(math.sin(myaw + self.start_yaw), math.cos(myaw + self.start_yaw))
        return wx, wy, wyaw

    def _on_goal_pose(self, msg: PoseStamped) -> None:
        frame = (msg.header.frame_id or self.map_frame).strip()
        px = float(msg.pose.position.x)
        py = float(msg.pose.position.y)
        pyaw = quat_to_yaw(
            float(msg.pose.orientation.x),
            float(msg.pose.orientation.y),
            float(msg.pose.orientation.z),
            float(msg.pose.orientation.w),
        )
        if frame == self.world_frame:
            self.goal_world_x, self.goal_world_y, self.goal_world_yaw = px, py, pyaw
            self.goal_map_x, self.goal_map_y, self.goal_map_yaw = self.world_pose_to_map(px, py, pyaw)
        else:
            self.goal_map_x, self.goal_map_y, self.goal_map_yaw = px, py, pyaw
            self.goal_world_x, self.goal_world_y, self.goal_world_yaw = self.map_pose_to_world(px, py, pyaw)
        self.has_goal = True
        self._publish_goal()
        self._publish_markers()
        self.get_logger().info(
            f"Updated goal from /goal_pose (frame='{frame}'): "
            f"map=({self.goal_map_x:.3f}, {self.goal_map_y:.3f}, yaw={self.goal_map_yaw:.3f}), "
            f"world=({self.goal_world_x:.3f}, {self.goal_world_y:.3f})"
        )

    def _publish_goal(self) -> None:
        if not self.has_goal:
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.pose.position.x = float(self.goal_map_x)
        msg.pose.position.y = float(self.goal_map_y)
        msg.pose.position.z = 0.0
        qx, qy, qz, qw = yaw_to_quat(self.goal_map_yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.pub_goal.publish(msg)

    def _publish_markers(self) -> None:
        arr = MarkerArray()
        now_msg = self.get_clock().now().to_msg()

        # 1. Start marker in map frame is always at (0, 0, 0) (green cylinder + arrow)
        m_start = Marker()
        m_start.header.stamp = now_msg
        m_start.header.frame_id = self.map_frame
        m_start.ns = 'start_goal'
        m_start.id = 0
        m_start.type = Marker.CYLINDER
        m_start.action = Marker.ADD
        m_start.pose.position.x = 0.0
        m_start.pose.position.y = 0.0
        m_start.pose.position.z = 0.15
        m_start.pose.orientation.w = 1.0
        m_start.scale.x = 0.28
        m_start.scale.y = 0.28
        m_start.scale.z = 0.30
        m_start.color.r = 0.10
        m_start.color.g = 0.88
        m_start.color.b = 0.22
        m_start.color.a = 0.85
        arr.markers.append(m_start)

        if self.has_goal:
            m_goal = Marker()
            m_goal.header.stamp = now_msg
            m_goal.header.frame_id = self.map_frame
            m_goal.ns = 'start_goal'
            m_goal.id = 1
            m_goal.type = Marker.CYLINDER
            m_goal.action = Marker.ADD
            m_goal.pose.position.x = float(self.goal_map_x)
            m_goal.pose.position.y = float(self.goal_map_y)
            m_goal.pose.position.z = 0.22
            m_goal.pose.orientation.w = 1.0
            m_goal.scale.x = 0.30
            m_goal.scale.y = 0.30
            m_goal.scale.z = 0.44
            m_goal.color.r = 0.95
            m_goal.color.g = 0.15
            m_goal.color.b = 0.15
            m_goal.color.a = 0.90
            arr.markers.append(m_goal)

        self.pub_markers.publish(arr)

    def _on_timer(self) -> None:
        self._publish_markers()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = GoalManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
