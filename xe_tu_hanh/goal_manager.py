#!/usr/bin/env python3
"""Goal Manager Node (`xe_tu_hanh/goal_manager.py`) for Step 5 + Interactive Route Planning.

Responsibilities:
  1. Receive the robot start pose in WORLD frame (`start_x`, `start_y`, `start_yaw`) and optional
     initial goal in WORLD frame (`has_initial_goal`, `goal_world_x`, `goal_world_y`, `goal_world_yaw`).
  2. Transform the initial WORLD goal into the SLAM `map` frame using the verified relation:
       map origin in world = (start_x, start_y, start_yaw)
       p_map = R(-start_yaw) * (p_world - p_start)
  3. Subscribe to `/goal_pose` (`geometry_msgs/msg/PoseStamped`, published by RViz2 "2D Goal Pose" or
     `control_panel`) and `/control_cmd` (`std_msgs/msg/String`, JSON commands: `replan`, `reset`, `set_start`).
  4. Compute shortest route (`maze` cell BFS or `room` Dijkstra + line-of-sight smoothing) and publish:
       - `/goal` (`geometry_msgs/msg/PoseStamped` in `map` frame, QoS Transient Local + Reliable)
       - `/planned_path` (`nav_msgs/msg/Path` in `map` frame, QoS Transient Local + Reliable)
       - `/goal_markers` (`visualization_msgs/msg/MarkerArray` in `map` frame, QoS Transient Local + Reliable)
"""

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray
from xe_tu_hanh.world_geometry import (
    nearest_cell,
    normalize_angle,
    plan_cell_path,
    plan_world_path,
    polyline_length,
    quat_to_yaw,
    yaw_to_quat,
)


class GoalManagerNode(Node):
    """Manages start and goal poses in `world` and `map` frames and publishes `/goal`, `/planned_path`, `/goal_markers`."""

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
        self.active_start_world_x = self.start_x
        self.active_start_world_y = self.start_y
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
        self.last_planned_world_pts: List[Tuple[float, float]] = []

        if self.has_goal:
            self.goal_map_x, self.goal_map_y, self.goal_map_yaw = self.world_pose_to_map(
                self.goal_world_x, self.goal_world_y, self.goal_world_yaw
            )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.pub_goal = self.create_publisher(PoseStamped, '/goal', latched_qos)
        self.pub_markers = self.create_publisher(MarkerArray, '/goal_markers', latched_qos)
        self.pub_path = self.create_publisher(Path, '/planned_path', latched_qos)
        self.sub_goal_pose = self.create_subscription(
            PoseStamped, '/goal_pose', self._on_goal_pose, 10
        )
        self.sub_control_cmd = self.create_subscription(
            String, '/control_cmd', self._on_control_cmd, 10
        )
        self.cur_map_xy: Tuple[float, float] = (0.0, 0.0)
        self.gz_world_xy: Optional[Tuple[float, float]] = None
        self.pose_hold_until_wall: float = 0.0
        self.sub_odom = self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.sub_dyn_pose = self.create_subscription(
            TFMessage, '/world/dynamic_pose', self._on_dynamic_pose, 10
        )

        self.cells_xy: Dict[str, Tuple[float, float]] = {}
        self.adj: Dict[str, List[str]] = {}
        self.sdf_xml: str = ''
        self._load_world_context()

        # Publish immediately on startup so any subscriber (or late joiner) gets `/goal` and `/goal_markers`
        if self.has_goal:
            self._publish_goal()
            self._publish_path(origin_world=(self.active_start_world_x, self.active_start_world_y))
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
        myaw = normalize_angle(wyaw - self.start_yaw)
        return mx, my, myaw

    def map_pose_to_world(self, mx: float, my: float, myaw: float = 0.0) -> Tuple[float, float, float]:
        c = math.cos(self.start_yaw)
        s = math.sin(self.start_yaw)
        wx = self.start_x + mx * c - my * s
        wy = self.start_y + mx * s + my * c
        wyaw = normalize_angle(myaw + self.start_yaw)
        return wx, wy, wyaw

    def _on_dynamic_pose(self, msg: TFMessage) -> None:
        if not msg.transforms or time.monotonic() < self.pose_hold_until_wall:
            return
        tr = msg.transforms[0].transform
        self.gz_world_xy = (float(tr.translation.x), float(tr.translation.y))

    def _get_robot_world_xy(self) -> Tuple[float, float]:
        if self.gz_world_xy is not None:
            return self.gz_world_xy
        try:
            if self.tf_buffer.can_transform(self.world_frame, 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform(self.world_frame, 'base_link', rclpy.time.Time())
                return float(t.transform.translation.x), float(t.transform.translation.y)
            if self.tf_buffer.can_transform(self.map_frame, 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform(self.map_frame, 'base_link', rclpy.time.Time())
                wx, wy, _ = self.map_pose_to_world(
                    float(t.transform.translation.x), float(t.transform.translation.y)
                )
                return wx, wy
        except Exception:
            pass
        wx, wy, _ = self.map_pose_to_world(self.cur_map_xy[0], self.cur_map_xy[1])
        return wx, wy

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
        self._publish_path()
        self._publish_markers()
        self.get_logger().info(
            f"Updated goal from /goal_pose (frame='{frame}'): "
            f"map=({self.goal_map_x:.3f}, {self.goal_map_y:.3f}, yaw={self.goal_map_yaw:.3f}), "
            f"world=({self.goal_world_x:.3f}, {self.goal_world_y:.3f})"
        )

    def _on_control_cmd(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            payload = {'action': msg.data.strip()}
        action = str(payload.get('action', '')).lower()
        if action == 'replan':
            if self.has_goal:
                self._publish_path()
                self._publish_goal()
                self._publish_markers()
        elif action in ('reset', 'set_start'):
            self.active_start_world_x = float(payload.get('x', self.start_x))
            self.active_start_world_y = float(payload.get('y', self.start_y))
            self.gz_world_xy = (self.active_start_world_x, self.active_start_world_y)
            self.pose_hold_until_wall = time.monotonic() + 0.35
            if self.has_goal:
                self._publish_path(origin_world=(self.active_start_world_x, self.active_start_world_y))
                self._publish_goal()
            self._publish_markers()

    def _load_world_context(self) -> None:
        try:
            pkg_share = get_package_share_directory('xe_tu_hanh')
            info_path = os.path.join(pkg_share, 'maps', 'current_scenario_info.json')
            if os.path.isfile(info_path):
                with open(info_path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                if info.get('layout') == 'maze' and 'cells' in info and 'adjacency' in info:
                    self.cells_xy = {
                        f"{c['r']},{c['c']}": (float(c['x']), float(c['y'])) for c in info['cells']
                    }
                    self.adj = {k: list(v) for k, v in info['adjacency'].items()}
            world_path = os.path.join(pkg_share, 'worlds', 'room.sdf')
            if os.path.isfile(world_path):
                with open(world_path, 'r', encoding='utf-8') as wf:
                    self.sdf_xml = wf.read()
        except Exception as exc:
            self.get_logger().warning(f'Could not load world context for route planning: {exc}')

    def _on_odom(self, msg: Odometry) -> None:
        self.cur_map_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def _publish_path(self, origin_world: Optional[Tuple[float, float]] = None) -> None:
        """Shortest route from current/origin position to the goal, published as nav_msgs/Path (map frame)."""
        if not self.has_goal:
            return
        cx, cy = origin_world if origin_world is not None else self._get_robot_world_xy()
        pts: Optional[List[Tuple[float, float]]] = None
        summary = ''
        if self.cells_xy:
            start_k = nearest_cell(self.cells_xy, cx, cy)
            goal_k = nearest_cell(self.cells_xy, self.goal_world_x, self.goal_world_y)
            route = plan_cell_path(self.adj, start_k, goal_k)
            if route is not None:
                pts = [(cx, cy)] + [self.cells_xy[k] for k in route]
                if math.hypot(pts[-1][0] - self.goal_world_x, pts[-1][1] - self.goal_world_y) > 0.05:
                    pts.append((self.goal_world_x, self.goal_world_y))
                summary = f'{len(route)} cells -> {goal_k} ({polyline_length(pts):.2f}m)'
        elif self.sdf_xml:
            pts = plan_world_path(self.sdf_xml, (cx, cy), (self.goal_world_x, self.goal_world_y))
            if pts is not None:
                summary = f'{len(pts)} waypoints ({polyline_length(pts):.2f}m)'

        if not pts:
            self.get_logger().warning('No route to goal found')
            return

        self.last_planned_world_pts = pts
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = self.map_frame
        for wx, wy in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, _ = self.world_pose_to_map(wx, wy)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)
        self.get_logger().info(f'Planned route: {summary}')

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
        smx, smy, _ = self.world_pose_to_map(self.active_start_world_x, self.active_start_world_y)

        # 1. Start marker in map frame (green cylinder)
        m_start = Marker()
        m_start.header.stamp = now_msg
        m_start.header.frame_id = self.map_frame
        m_start.ns = 'start_goal'
        m_start.id = 0
        m_start.type = Marker.CYLINDER
        m_start.action = Marker.ADD
        m_start.pose.position.x = float(smx)
        m_start.pose.position.y = float(smy)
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
