#!/usr/bin/env python3
"""Interactive 2D Control Panel & Telemetry Dashboard (`xe_tu_hanh/control_panel.py`).

Features:
  - Modern dark-slate 2D canvas rendering:
      * World walls & obstacles (color-coded by type),
      * Real-time 360-deg LiDAR point cloud overlay (`/scan`, toggleable),
      * Real-time SLAM OccupancyGrid overlay (`/map`, toggleable),
      * Maze cell grid with route tinting & hover highlight,
      * Previous run trajectory (purple dashed line) vs current trajectory (sky-blue) for run-to-run comparison,
      * 4-wheeled robot chassis + LiDAR turret + heading arrow,
      * Multi-stop waypoint queue (`Ctrl + Left-Click` to chain waypoints `W1 -> W2 -> W3`),
      * Manual keyboard teleop (`WASD` or Arrow keys, `Space` to stop).
  - Uses exact Gazebo physical ground-truth pose (`/world/dynamic_pose`) with TF/odom fallback.
"""

from collections import deque
import json
import math
import os
import subprocess
import time
import tkinter as tk
from tkinter import ttk
from typing import Deque, Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
import tf2_ros
from xe_tu_hanh.world_geometry import (
    nearest_cell,
    normalize_angle,
    parse_sdf_primitives,
    polyline_length,
    quat_to_yaw,
    yaw_to_quat,
)

try:
    from gz.msgs.boolean_pb2 import Boolean
    from gz.msgs.pose_v_pb2 import Pose_V
    import gz.transport
    HAS_GZ_TRANSPORT = True
except Exception:
    HAS_GZ_TRANSPORT = False


class ControlPanelNode(Node):
    """ROS 2 backend node for the Tkinter Control Panel."""

    def __init__(self) -> None:
        super().__init__('control_panel')

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.pub_goal_pose = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.pub_ctrl = self.create_publisher(String, '/control_cmd', 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)

        self.sub_goal = self.create_subscription(PoseStamped, '/goal', self._on_goal, latched_qos)
        self.sub_path = self.create_subscription(Path, '/planned_path', self._on_path, latched_qos)
        self.sub_reached = self.create_subscription(
            Bool, '/goal_reached', self._on_reached, latched_qos
        )
        self.sub_odom = self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.sub_dyn_pose = self.create_subscription(
            TFMessage, '/world/dynamic_pose', self._on_dynamic_pose, 10
        )
        self.sub_scan = self.create_subscription(LaserScan, '/scan', self._on_scan, 10)
        self.sub_map = self.create_subscription(OccupancyGrid, '/map', self._on_map, 5)
        self.sub_state = self.create_subscription(String, '/avoid_state', self._on_state, 10)
        self.sub_class = self.create_subscription(String, '/obstacle_class', self._on_class, 10)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.gz_node = gz.transport.Node() if HAS_GZ_TRANSPORT else None

        self.layout: str = 'maze'
        self.seed: int = 0
        self.initial_start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.active_start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.goal_world_xy: Optional[Tuple[float, float]] = None
        self.cells_xy: Dict[str, Tuple[float, float]] = {}
        self.cell_size: float = 1.4
        self.prims: List[Dict] = []
        self.obstacles_info: List[Dict] = []
        self.world_bounds: Tuple[float, float, float, float] = (-4.5, -4.5, 4.5, 4.5)

        self.robot_world_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.gz_world_pose: Optional[Tuple[float, float, float]] = None
        self.teleport_cooldown_until: float = 0.0
        self.odom_xy_yaw: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.planned_world_pts: List[Tuple[float, float]] = []
        self.trail_world_pts: List[Tuple[float, float]] = []
        self.prev_trail_world_pts: List[Tuple[float, float]] = []
        self.lidar_world_pts: List[Tuple[float, float]] = []
        self.slam_occ_world_pts: List[Tuple[float, float]] = []
        self.slam_free_ratio: float = 0.0

        self.waypoint_queue: Deque[Tuple[float, float, str]] = deque()
        self.next_waypoint_ready_at: float = 0.0

        self.travelled_m: float = 0.0
        self.optimal_m: float = 0.0
        self.leg_start_wall: float = time.monotonic()
        self.leg_recorded: bool = False
        self.run_history: List[Dict] = []

        self.avoid_state: str = 'FORWARD'
        self.cnn_class: str = 'none:1.00'
        self.goal_reached: bool = False
        self.paused: bool = False
        self.manual_cmd_until: float = 0.0
        self.manual_lin: float = 0.0
        self.manual_ang: float = 0.0

        self._load_scenario()

    def _load_scenario(self) -> None:
        try:
            pkg_share = get_package_share_directory('xe_tu_hanh')
            info_path = os.path.join(pkg_share, 'maps', 'current_scenario_info.json')
            if os.path.isfile(info_path):
                with open(info_path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                self.layout = str(info.get('layout', 'room'))
                self.seed = int(info.get('seed', 0))
                self.cell_size = float(info.get('cell_size', 1.4))
                sp = info.get('start_pose') or info.get('start') or {}
                self.initial_start_pose = (
                    float(sp.get('x', 0.0)),
                    float(sp.get('y', 0.0)),
                    float(sp.get('yaw', 0.0)),
                )
                self.active_start_pose = self.initial_start_pose
                self.robot_world_pose = self.initial_start_pose
                gp = info.get('goal_pose') or info.get('goal')
                if isinstance(gp, dict) and 'x' in gp and 'y' in gp:
                    self.goal_world_xy = (float(gp['x']), float(gp['y']))
                if 'cells' in info:
                    for c in info['cells']:
                        self.cells_xy[f"{c['r']},{c['c']}"] = (float(c['x']), float(c['y']))
                self.obstacles_info = list(info.get('obstacles', []))

            world_path = os.path.join(pkg_share, 'worlds', 'room.sdf')
            if os.path.isfile(world_path):
                with open(world_path, 'r', encoding='utf-8') as wf:
                    self.prims = parse_sdf_primitives(wf.read())
                if self.prims:
                    xs, ys = [], []
                    for p in self.prims:
                        r = p['r'] if p['kind'] == 'cyl' else 0.5 * math.hypot(p['sx'], p['sy'])
                        xs.extend([p['x'] - r, p['x'] + r])
                        ys.extend([p['y'] - r, p['y'] + r])
                    pad = 0.45
                    self.world_bounds = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        except Exception as exc:
            self.get_logger().warning(f'Scenario load warning: {exc}')

    def map_to_world(self, mx: float, my: float, myaw: float = 0.0) -> Tuple[float, float, float]:
        sx, sy, syaw = self.initial_start_pose
        c = math.cos(syaw)
        s = math.sin(syaw)
        wx = sx + mx * c - my * s
        wy = sy + mx * s + my * c
        return wx, wy, normalize_angle(syaw + myaw)

    def _on_dynamic_pose(self, msg: TFMessage) -> None:
        if not msg.transforms or time.monotonic() < self.teleport_cooldown_until:
            return
        tr = msg.transforms[0].transform
        q = tr.rotation
        self.gz_world_pose = (
            float(tr.translation.x),
            float(tr.translation.y),
            quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w)),
        )

    def _on_scan(self, msg: LaserScan) -> None:
        rx, ry, ryaw = self.robot_world_pose
        pts: List[Tuple[float, float]] = []
        angle = float(msg.angle_min)
        inc = float(msg.angle_increment)
        r_min = max(0.08, float(msg.range_min))
        r_max = min(8.0, float(msg.range_max))
        # Sample every 4th ray (~90 points) for fast 2D canvas rendering
        for idx, raw_r in enumerate(msg.ranges):
            if idx % 4 == 0 and not math.isnan(raw_r) and not math.isinf(raw_r):
                if r_min <= raw_r <= r_max:
                    ray_yaw = ryaw + angle
                    pts.append((rx + raw_r * math.cos(ray_yaw), ry + raw_r * math.sin(ray_yaw)))
            angle += inc
        self.lidar_world_pts = pts

    def _on_map(self, msg: OccupancyGrid) -> None:
        w = int(msg.info.width)
        h = int(msg.info.height)
        res = float(msg.info.resolution)
        if w <= 0 or h <= 0 or res <= 0.0:
            return
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        data = msg.data
        total = len(data)
        known = sum(1 for v in data[::4] if v >= 0) * 4
        self.slam_free_ratio = min(100.0, (known / max(1, total)) * 100.0)

        occ_pts: List[Tuple[float, float]] = []
        step = max(1, int(round(0.15 / res)))
        for row in range(0, h, step):
            base = row * w
            my = oy + (row + 0.5) * res
            for col in range(0, w, step):
                val = data[base + col]
                if val >= 65:
                    mx = ox + (col + 0.5) * res
                    wx, wy, _ = self.map_to_world(mx, my)
                    occ_pts.append((wx, wy))
                    if len(occ_pts) >= 450:
                        break
            if len(occ_pts) >= 450:
                break
        self.slam_occ_world_pts = occ_pts

    def update_robot_pose_from_tf(self) -> None:
        now = time.monotonic()
        if self.manual_cmd_until > 0.0:
            if now < self.manual_cmd_until:
                tw = Twist()
                tw.linear.x = float(self.manual_lin)
                tw.angular.z = float(self.manual_ang)
                self.pub_cmd_vel.publish(tw)
            else:
                self.manual_cmd_until = 0.0
                self.manual_lin = 0.0
                self.manual_ang = 0.0
                self.pub_cmd_vel.publish(Twist())

        if now < self.teleport_cooldown_until:
            return
        pose: Optional[Tuple[float, float, float]] = self.gz_world_pose
        if pose is None:
            try:
                if self.tf_buffer.can_transform('world', 'base_link', rclpy.time.Time()):
                    t = self.tf_buffer.lookup_transform('world', 'base_link', rclpy.time.Time())
                    q = t.transform.rotation
                    pose = (
                        float(t.transform.translation.x),
                        float(t.transform.translation.y),
                        quat_to_yaw(q.x, q.y, q.z, q.w),
                    )
                elif self.tf_buffer.can_transform('map', 'base_link', rclpy.time.Time()):
                    t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
                    q = t.transform.rotation
                    pose = self.map_to_world(
                        float(t.transform.translation.x),
                        float(t.transform.translation.y),
                        quat_to_yaw(q.x, q.y, q.z, q.w),
                    )
            except Exception:
                pass
        if pose is None:
            pose = self.map_to_world(*self.odom_xy_yaw)
        self.robot_world_pose = pose
        if not self.trail_world_pts:
            self.trail_world_pts.append((pose[0], pose[1]))
        else:
            lx, ly = self.trail_world_pts[-1]
            step = math.hypot(pose[0] - lx, pose[1] - ly)
            if 0.02 <= step <= 0.70:
                self.travelled_m += step
                self.trail_world_pts.append((pose[0], pose[1]))
                if len(self.trail_world_pts) > 600:
                    self.trail_world_pts = self.trail_world_pts[-600:]
            elif step > 0.70:
                self.trail_world_pts = [(pose[0], pose[1])]

        # Pop next waypoint automatically if current goal was reached and waypoint queue is non-empty
        if (
            self.goal_reached
            and self.waypoint_queue
            and self.next_waypoint_ready_at > 0.0
            and now >= self.next_waypoint_ready_at
        ):
            wx, wy, _ = self.waypoint_queue.popleft()
            self.next_waypoint_ready_at = 0.0
            self.send_goal_world(wx, wy, clear_queue=False)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.odom_xy_yaw = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y),
            quat_to_yaw(q.x, q.y, q.z, q.w),
        )

    def _on_goal(self, msg: PoseStamped) -> None:
        frame = (msg.header.frame_id or 'map').strip()
        px, py = float(msg.pose.position.x), float(msg.pose.position.y)
        if frame == 'world':
            self.goal_world_xy = (px, py)
        else:
            wx, wy, _ = self.map_to_world(px, py)
            self.goal_world_xy = (wx, wy)

    def _on_path(self, msg: Path) -> None:
        frame = (msg.header.frame_id or 'map').strip()
        pts: List[Tuple[float, float]] = []
        for ps in msg.poses:
            px, py = float(ps.pose.position.x), float(ps.pose.position.y)
            if frame == 'world':
                pts.append((px, py))
            else:
                wx, wy, _ = self.map_to_world(px, py)
                pts.append((wx, wy))
        self.planned_world_pts = pts
        self.optimal_m = polyline_length(pts) if len(pts) >= 2 else 0.0

    def _cell_or_xy_tag(self, wx: float, wy: float) -> str:
        if self.cells_xy:
            k = nearest_cell(self.cells_xy, wx, wy)
            if k is not None:
                return k
        return f'{wx:.1f},{wy:.1f}'

    def _on_reached(self, msg: Bool) -> None:
        reached = bool(msg.data)
        if reached and not self.goal_reached and not self.leg_recorded and self.travelled_m > 0.25:
            self.leg_recorded = True
            dur = max(0.1, time.monotonic() - self.leg_start_wall)
            opt = self.optimal_m if self.optimal_m > 0.1 else self.travelled_m
            eff = min(100.0, (opt / max(0.1, self.travelled_m)) * 100.0)
            s_tag = self._cell_or_xy_tag(self.active_start_pose[0], self.active_start_pose[1])
            g_tag = (
                self._cell_or_xy_tag(self.goal_world_xy[0], self.goal_world_xy[1])
                if self.goal_world_xy
                else '?'
            )
            self.run_history.append({
                'idx': len(self.run_history) + 1,
                'route': f'{s_tag}->{g_tag}',
                'travel_m': self.travelled_m,
                'opt_m': opt,
                'dur_s': dur,
                'eff': eff,
            })
            if len(self.trail_world_pts) >= 2:
                self.prev_trail_world_pts = list(self.trail_world_pts)
            if self.waypoint_queue:
                self.next_waypoint_ready_at = time.monotonic() + 0.65
        self.goal_reached = reached

    def _on_state(self, msg: String) -> None:
        self.avoid_state = msg.data.strip()

    def _on_class(self, msg: String) -> None:
        self.cnn_class = msg.data.strip()

    def _archive_current_trail_if_any(self) -> None:
        if len(self.trail_world_pts) >= 5:
            self.prev_trail_world_pts = list(self.trail_world_pts)

    def send_goal_world(self, wx: float, wy: float, clear_queue: bool = True) -> None:
        if clear_queue:
            self.waypoint_queue.clear()
        self._archive_current_trail_if_any()
        rx, ry, ryaw = self.robot_world_pose
        self.active_start_pose = (rx, ry, ryaw)
        self.goal_world_xy = (wx, wy)
        self.goal_reached = False
        self.leg_recorded = False
        self.leg_start_wall = time.monotonic()
        self.paused = False
        self.travelled_m = 0.0
        self.trail_world_pts = [(rx, ry)]
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'world'
        msg.pose.position.x = float(wx)
        msg.pose.position.y = float(wy)
        msg.pose.orientation.w = 1.0
        self.pub_goal_pose.publish(msg)

    def enqueue_waypoint(self, wx: float, wy: float, tag: str) -> None:
        if self.goal_world_xy is None or self.goal_reached:
            self.send_goal_world(wx, wy, clear_queue=False)
        else:
            self.waypoint_queue.append((wx, wy, tag))

    def send_replan(self) -> None:
        self._archive_current_trail_if_any()
        rx, ry, ryaw = self.robot_world_pose
        self.active_start_pose = (rx, ry, ryaw)
        self.goal_reached = False
        self.leg_recorded = False
        self.leg_start_wall = time.monotonic()
        self.paused = False
        self.travelled_m = 0.0
        self.trail_world_pts = [(rx, ry)]
        self.pub_ctrl.publish(String(data=json.dumps({'action': 'replan'})))

    def set_paused(self, pause_state: bool) -> None:
        self.paused = pause_state
        act = 'pause' if self.paused else 'resume'
        self.pub_ctrl.publish(String(data=json.dumps({'action': act})))
        if self.paused:
            self.pub_cmd_vel.publish(Twist())

    def toggle_pause(self) -> None:
        self.set_paused(not self.paused)

    def send_manual_jog(self, lin: float, ang: float, duration: float = 0.35) -> None:
        if not self.paused:
            self.set_paused(True)
        self.manual_lin = lin
        self.manual_ang = ang
        self.manual_cmd_until = time.monotonic() + duration
        tw = Twist()
        tw.linear.x = float(lin)
        tw.angular.z = float(ang)
        self.pub_cmd_vel.publish(tw)

    def teleport_robot_world(self, wx: float, wy: float, wyaw: Optional[float] = None) -> None:
        self._archive_current_trail_if_any()
        if wyaw is None:
            if self.goal_world_xy is not None:
                wyaw = math.atan2(self.goal_world_xy[1] - wy, self.goal_world_xy[0] - wx)
            else:
                wyaw = self.initial_start_pose[2]
        self.teleport_cooldown_until = time.monotonic() + 0.40
        self.manual_cmd_until = 0.0
        self.pub_cmd_vel.publish(Twist())
        if self.gz_node is not None:
            try:
                req_v = Pose_V()
                p = req_v.pose.add()
                p.name = 'xe_tu_hanh'
                p.position.x = float(wx)
                p.position.y = float(wy)
                p.position.z = 0.033
                qx, qy, qz, qw = yaw_to_quat(wyaw)
                p.orientation.x = qx
                p.orientation.y = qy
                p.orientation.z = qz
                p.orientation.w = qw
                self.gz_node.request('/world/room_world/set_pose_vector', req_v, Pose_V, Boolean, 1000)
            except Exception as exc:
                self.get_logger().warning(f'Gazebo set_pose_vector warning: {exc}')

        self.active_start_pose = (wx, wy, wyaw)
        self.gz_world_pose = (wx, wy, wyaw)
        self.robot_world_pose = (wx, wy, wyaw)
        self.trail_world_pts = [(wx, wy)]
        self.travelled_m = 0.0
        self.goal_reached = False
        self.leg_recorded = False
        self.leg_start_wall = time.monotonic()
        self.paused = False
        self.pub_ctrl.publish(
            String(data=json.dumps({'action': 'set_start', 'x': wx, 'y': wy, 'yaw': wyaw}))
        )


class ControlPanelGUI:
    """Sleek dark-slate Tkinter GUI wrapping ControlPanelNode."""

    BG_MAIN = '#0f172a'
    BG_CARD = '#1e293b'
    BG_CANVAS = '#090f1d'
    FG_TEXT = '#f8fafc'
    FG_MUTED = '#94a3b8'
    ACCENT_BLUE = '#38bdf8'
    ACCENT_GREEN = '#10b981'
    ACCENT_RED = '#f43f5e'
    ACCENT_AMBER = '#f59e0b'
    ACCENT_PURPLE = '#c084fc'

    def __init__(self, node: ControlPanelNode) -> None:
        self.node = node
        self.root = tk.Tk()
        self.root.title('Bảng Điều Khiển Xe Tự Hành 4 Bánh — ROS 2 & Gazebo')
        self.root.configure(bg=self.BG_MAIN)
        self.root.geometry('1120x740')
        self.root.minsize(980, 650)

        self.canvas_size = 560
        self.hover_world_xy: Optional[Tuple[float, float]] = None
        self.hover_cell_k: Optional[str] = None
        self.show_lidar = tk.BooleanVar(value=True)
        self.show_slam = tk.BooleanVar(value=True)
        self.show_prev_trail = tk.BooleanVar(value=True)
        self.status_banner_text = tk.StringVar(
            value='[HƯỚNG DẪN] Click Trái: Chọn Đích | Ctrl+Click Trái: Xếp hàng nhiều Đích | Click Phải: Dịch chuyển Xe | Phím WASD/Mũi tên: Lái tay'
        )

        self._build_layout()
        self._bind_keyboard_teleop()
        self.root.after(50, self._tick)

    def _build_layout(self) -> None:
        # Top header bar
        header = tk.Frame(self.root, bg='#020617', padx=16, pady=9)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            header,
            text='▲  TRUNG TÂM ĐIỀU KHIỂN & DẪN ĐƯỜNG XE TỰ HÀNH',
            bg='#020617',
            fg=self.FG_TEXT,
            font=('Segoe UI', 12, 'bold'),
        ).pack(side=tk.LEFT)
        mode_txt = f"Bản đồ: {self.node.layout.upper()} (seed={self.node.seed})"
        tk.Label(
            header,
            text=mode_txt,
            bg='#1e293b',
            fg=self.ACCENT_BLUE,
            font=('Segoe UI', 10, 'bold'),
            padx=12,
            pady=4,
        ).pack(side=tk.RIGHT)

        # Bottom status bar (packed before body so it is never clipped)
        footer = tk.Frame(self.root, bg='#020617', padx=14, pady=6)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Label(
            footer, textvariable=self.status_banner_text, bg='#020617', fg=self.FG_MUTED,
            font=('Segoe UI', 9),
        ).pack(side=tk.LEFT)

        # Main body: Left 2D interactive map + Right control deck
        body = tk.Frame(self.root, bg=self.BG_MAIN, padx=12, pady=8)
        body.pack(fill=tk.BOTH, expand=True)

        # Right column: Telemetry cards + Action controls (fixed width 410)
        right = tk.Frame(body, bg=self.BG_MAIN, width=410)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(12, 0))
        right.pack_propagate(False)

        left_frame = tk.Frame(
            body, bg=self.BG_CARD, padx=10, pady=8, highlightthickness=1, highlightbackground='#334155'
        )
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Top toolbar inside left_frame: Layer toggles
        layer_bar = tk.Frame(left_frame, bg=self.BG_CARD, pady=2)
        layer_bar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))
        tk.Label(
            layer_bar, text='Lớp hiển thị:', bg=self.BG_CARD, fg=self.FG_MUTED, font=('Segoe UI', 9, 'bold')
        ).pack(side=tk.LEFT, padx=(0, 6))
        for var, txt, col in [
            (self.show_lidar, 'Tia LiDAR (/scan)', '#fde047'),
            (self.show_slam, 'Tường SLAM (/map)', '#38bdf8'),
            (self.show_prev_trail, 'Quỹ đạo lần chạy trước', self.ACCENT_PURPLE),
        ]:
            cb = tk.Checkbutton(
                layer_bar, text=txt, variable=var, bg=self.BG_CARD, fg=col,
                selectcolor='#0f172a', activebackground=self.BG_CARD, activeforeground=col,
                font=('Segoe UI', 9, 'bold'), highlightthickness=0, bd=0,
            )
            cb.pack(side=tk.LEFT, padx=6)

        # Pack legend at BOTTOM of left_frame first so canvas never squeezes it out
        legend = tk.Frame(left_frame, bg=self.BG_CARD, pady=4)
        legend.pack(side=tk.BOTTOM, fill=tk.X)
        for color, lbl in [
            (self.ACCENT_GREEN, '● Điểm đầu & Đường ngắn nhất'),
            (self.ACCENT_RED, '● Đích (Goal)'),
            (self.ACCENT_BLUE, '▲ Xe & Quỹ đạo hiện tại'),
            (self.ACCENT_PURPLE, '--- Quỹ đạo lần trước'),
            (self.ACCENT_AMBER, '■ Vật cản'),
        ]:
            tk.Label(
                legend, text=lbl, bg=self.BG_CARD, fg=color, font=('Segoe UI', 8, 'bold'), padx=5
            ).pack(side=tk.LEFT)

        self.canvas = tk.Canvas(
            left_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg=self.BG_CANVAS,
            highlightthickness=1,
            highlightbackground='#1e293b',
            cursor='crosshair',
        )
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.bind('<Button-1>', self._on_left_click)
        self.canvas.bind('<Control-Button-1>', self._on_ctrl_left_click)
        self.canvas.bind('<Button-3>', self._on_right_click)
        self.canvas.bind('<Shift-Button-1>', self._on_right_click)
        self.canvas.bind('<Motion>', self._on_mouse_move)
        self.canvas.bind('<Leave>', self._on_mouse_leave)

        # 1. Telemetry Card
        card_tele = self._make_card(right, '■  TRẠNG THÁI & ĐO LƯỜNG THỜI GIAN THỰC')
        self.lbl_state = self._make_metric_row(card_tele, 'Trạng thái FSM:', 'FORWARD', self.ACCENT_GREEN)
        self.lbl_cnn = self._make_metric_row(card_tele, 'Nhận diện CNN:', 'none (100%)', self.ACCENT_BLUE)
        self.lbl_pose = self._make_metric_row(card_tele, 'Vị trí (x, y, góc):', '(0.00, 0.00, 0°)', self.FG_TEXT)
        self.lbl_dist = self._make_metric_row(card_tele, 'Khoảng cách đích:', '-- m', self.ACCENT_AMBER)
        self.lbl_route = self._make_metric_row(card_tele, 'Đã đi / Tối ưu:', '0.00 / 0.00 m', self.FG_TEXT)
        self.lbl_eff = self._make_metric_row(card_tele, 'Hiệu suất & SLAM:', '-- %', self.ACCENT_PURPLE)

        # 2. Goal Picker & Multi-Waypoint Card
        card_goal = self._make_card(right, '●  CHỌN ĐIỂM ĐẾN & HÀNH TRÌNH ĐA ĐIỂM')
        if self.node.cells_xy:
            row_cell = tk.Frame(card_goal, bg=self.BG_CARD)
            row_cell.pack(fill=tk.X, pady=2)
            tk.Label(
                row_cell, text='Chọn ô mê cung (r,c):', bg=self.BG_CARD, fg=self.FG_MUTED,
                font=('Segoe UI', 9),
            ).pack(side=tk.LEFT)
            cell_keys = sorted(
                self.node.cells_xy.keys(),
                key=lambda k: (int(k.split(',')[0]), int(k.split(',')[1])),
            )
            self.combo_cell = ttk.Combobox(row_cell, values=cell_keys, width=10, state='readonly')
            default_cell = '5,5' if '5,5' in cell_keys else cell_keys[-1]
            self.combo_cell.set(default_cell)
            self.combo_cell.pack(side=tk.RIGHT)
            self.combo_cell.bind('<<ComboboxSelected>>', self._on_cell_combo_selected)

        row_xy = tk.Frame(card_goal, bg=self.BG_CARD)
        row_xy.pack(fill=tk.X, pady=3)
        tk.Label(
            row_xy, text='Tọa độ đích (m):', bg=self.BG_CARD, fg=self.FG_MUTED, font=('Segoe UI', 9)
        ).pack(side=tk.LEFT)
        gx0 = self.node.goal_world_xy[0] if self.node.goal_world_xy else 3.5
        gy0 = self.node.goal_world_xy[1] if self.node.goal_world_xy else 3.5
        self.entry_y = tk.Entry(
            row_xy, width=7, bg='#0f172a', fg=self.FG_TEXT, insertbackground=self.FG_TEXT,
            relief=tk.FLAT, highlightthickness=1, highlightbackground='#475569',
            font=('Consolas', 10),
        )
        self.entry_y.insert(0, f'{gy0:.2f}')
        self.entry_y.pack(side=tk.RIGHT, padx=(2, 0))
        tk.Label(row_xy, text='Y:', bg=self.BG_CARD, fg=self.FG_MUTED, font=('Segoe UI', 9)).pack(
            side=tk.RIGHT, padx=(8, 2)
        )
        self.entry_x = tk.Entry(
            row_xy, width=7, bg='#0f172a', fg=self.FG_TEXT, insertbackground=self.FG_TEXT,
            relief=tk.FLAT, highlightthickness=1, highlightbackground='#475569',
            font=('Consolas', 10),
        )
        self.entry_x.insert(0, f'{gx0:.2f}')
        self.entry_x.pack(side=tk.RIGHT, padx=(2, 0))
        tk.Label(row_xy, text='X:', bg=self.BG_CARD, fg=self.FG_MUTED, font=('Segoe UI', 9)).pack(
            side=tk.RIGHT, padx=(4, 2)
        )

        self._make_button(
            card_goal, '▶  Đi tới Đích đã chọn (Go to Goal)', '#059669', '#047857', self._on_btn_go_goal
        ).pack(fill=tk.X, pady=(4, 2))

        row_wp = tk.Frame(card_goal, bg=self.BG_CARD)
        row_wp.pack(fill=tk.X, pady=(2, 0))
        self.lbl_waypoints = tk.Label(
            row_wp, text='Hàng đợi (Ctrl+Click): Trống', bg=self.BG_CARD, fg=self.FG_MUTED,
            font=('Segoe UI', 8),
        )
        self.lbl_waypoints.pack(side=tk.LEFT)
        tk.Button(
            row_wp, text='Xóa hàng đợi', command=self._on_btn_clear_queue, bg='#334155', fg='#e2e8f0',
            activebackground='#475569', relief=tk.FLAT, font=('Segoe UI', 8), padx=6, pady=1, cursor='hand2',
        ).pack(side=tk.RIGHT)

        # 3. Quick Control Buttons Card
        card_act = self._make_card(right, '⚡  ĐIỀU KHIỂN NHANH & LÁI TAY (WASD / PHÍM MŨI TÊN)')
        self._make_button(
            card_act, '↻  Tính lại đường ngắn nhất (Replan)', '#0284c7', '#0369a1',
            self._on_btn_replan,
        ).pack(fill=tk.X, pady=2)

        self.btn_pause = self._make_button(
            card_act, '||  Tạm dừng / Lái tay WASD (Pause)', '#d97706', '#b45309', self._on_btn_pause
        )
        self.btn_pause.pack(fill=tk.X, pady=2)

        self._make_button(
            card_act, '<<  Reset xe về Điểm Đầu (Start)', '#e11d48', '#be123c', self._on_btn_reset_start
        ).pack(fill=tk.X, pady=2)

        row_sub_btns = tk.Frame(card_act, bg=self.BG_CARD)
        row_sub_btns.pack(fill=tk.X, pady=2)
        self._make_button(
            row_sub_btns, '× Xóa vết quỹ đạo', '#475569', '#334155', self._on_btn_clear_trail
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        self._make_button(
            row_sub_btns, '[+] Lưu bản đồ SLAM', '#7c3aed', '#6d28d9', self._on_btn_save_map
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        # 4. Run History & Optimization Comparison Card (Lần 1 vs Lần sau)
        card_hist = self._make_card(right, '★  SO SÁNH CÁC LẦN CHẠY (LẦN 1 vs LẦN SAU)')
        self.lbl_hist_summary = tk.Label(
            card_hist,
            text='Chưa có lượt về đích. Khi xe tới đích, kết quả Lần #1, #2...\nsẽ tự động lưu tại đây để so sánh độ tối ưu đường đi.',
            bg='#0f172a',
            fg=self.FG_MUTED,
            justify=tk.LEFT,
            anchor='nw',
            padx=8,
            pady=6,
            font=('Consolas', 8),
        )
        self.lbl_hist_summary.pack(fill=tk.BOTH, expand=True)

    def _bind_keyboard_teleop(self) -> None:
        self.root.bind('<Up>', lambda e: self._on_key_drive(0.32, 0.0))
        self.root.bind('<Down>', lambda e: self._on_key_drive(-0.24, 0.0))
        self.root.bind('<Left>', lambda e: self._on_key_drive(0.0, 1.15))
        self.root.bind('<Right>', lambda e: self._on_key_drive(0.0, -1.15))
        self.root.bind('<w>', lambda e: self._on_key_drive(0.32, 0.0))
        self.root.bind('<s>', lambda e: self._on_key_drive(-0.24, 0.0))
        self.root.bind('<a>', lambda e: self._on_key_drive(0.0, 1.15))
        self.root.bind('<d>', lambda e: self._on_key_drive(0.0, -1.15))
        self.root.bind('<space>', lambda e: self._on_key_drive(0.0, 0.0))

    def _on_key_drive(self, lin: float, ang: float) -> None:
        focused = self.root.focus_get()
        if focused in (self.entry_x, self.entry_y):
            return
        self.node.send_manual_jog(lin, ang, duration=0.38)
        self.btn_pause.configure(text='▶  Tiếp tục chạy Tự Động (Auto)', bg='#059669')
        self.status_banner_text.set(
            f'[LÁI TAY WASD] v={lin:+.2f} m/s, w={ang:+.2f} rad/s — Bấm "Tiếp tục chạy Tự Động" để xe tự đi về đích'
        )

    def _make_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        card = tk.Frame(parent, bg=self.BG_CARD, padx=11, pady=7, highlightthickness=1,
                        highlightbackground='#334155')
        card.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            card, text=title, bg=self.BG_CARD, fg=self.ACCENT_BLUE, font=('Segoe UI', 9, 'bold')
        ).pack(anchor='w', pady=(0, 4))
        return card

    def _make_metric_row(self, parent: tk.Widget, label: str, value: str, color: str) -> tk.Label:
        row = tk.Frame(parent, bg=self.BG_CARD)
        row.pack(fill=tk.X, pady=1)
        tk.Label(row, text=label, bg=self.BG_CARD, fg=self.FG_MUTED,
                 font=('Segoe UI', 9)).pack(side=tk.LEFT)
        val_lbl = tk.Label(row, text=value, bg=self.BG_CARD, fg=color,
                           font=('Consolas', 10, 'bold'))
        val_lbl.pack(side=tk.RIGHT)
        return val_lbl

    def _make_button(self, parent: tk.Widget, text: str, bg: str, active_bg: str, cmd) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg='#ffffff',
            activebackground=active_bg,
            activeforeground='#ffffff',
            font=('Segoe UI', 9, 'bold'),
            relief=tk.FLAT,
            padx=6,
            pady=5,
            cursor='hand2',
        )

    # ------------------------------------------------------------------
    # Coordinate transforms between World (m) and Canvas (px)
    # ------------------------------------------------------------------
    def _w2c(self, wx: float, wy: float) -> Tuple[float, float]:
        w = max(100, self.canvas.winfo_width())
        h = max(100, self.canvas.winfo_height())
        x0, y0, x1, y1 = self.node.world_bounds
        span = max(x1 - x0, y1 - y0, 1.0)
        scale = min(w, h) / span
        cx = (w - (x1 - x0) * scale) * 0.5 + (wx - x0) * scale
        cy = (h - (y1 - y0) * scale) * 0.5 + (y1 - wy) * scale
        return cx, cy

    def _c2w(self, cx: float, cy: float) -> Tuple[float, float]:
        w = max(100, self.canvas.winfo_width())
        h = max(100, self.canvas.winfo_height())
        x0, y0, x1, y1 = self.node.world_bounds
        span = max(x1 - x0, y1 - y0, 1.0)
        scale = min(w, h) / span
        ox = (w - (x1 - x0) * scale) * 0.5
        oy = (h - (y1 - y0) * scale) * 0.5
        wx = x0 + (cx - ox) / scale
        wy = y1 - (cy - oy) / scale
        return wx, wy

    # ------------------------------------------------------------------
    # Mouse & Button callbacks
    # ------------------------------------------------------------------
    def _snap_goal(self, wx: float, wy: float) -> Tuple[float, float, str]:
        if self.node.cells_xy:
            k = nearest_cell(self.node.cells_xy, wx, wy)
            if k is not None:
                cx, cy = self.node.cells_xy[k]
                if hasattr(self, 'combo_cell'):
                    self.combo_cell.set(k)
                return cx, cy, f'ô ({k})'
        return wx, wy, f'({wx:.2f}, {wy:.2f})'

    def _on_left_click(self, event) -> None:
        self.canvas.focus_set()
        wx, wy = self._c2w(event.x, event.y)
        gx, gy, tag = self._snap_goal(wx, wy)
        self._set_entries(gx, gy)
        self.node.send_goal_world(gx, gy, clear_queue=True)
        self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
        self.status_banner_text.set(f'[OK] Đã đặt Điểm Đến mới tại {tag} -> tự động vẽ đường ngắn nhất!')

    def _on_ctrl_left_click(self, event) -> None:
        self.canvas.focus_set()
        wx, wy = self._c2w(event.x, event.y)
        gx, gy, tag = self._snap_goal(wx, wy)
        self.node.enqueue_waypoint(gx, gy, tag)
        q_len = len(self.node.waypoint_queue)
        self.status_banner_text.set(
            f'[HÀNH TRÌNH ĐA ĐIỂM] Đã thêm {tag} vào hàng đợi (còn {q_len} điểm tiếp theo)!'
        )

    def _on_right_click(self, event) -> None:
        self.canvas.focus_set()
        wx, wy = self._c2w(event.x, event.y)
        sx, sy, tag = self._snap_goal(wx, wy)
        self.node.teleport_robot_world(sx, sy)
        self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
        self.status_banner_text.set(f'[<<] Đã dịch chuyển xe (Điểm Đầu mới) tới {tag} và tính lại đường đi!')

    def _on_mouse_move(self, event) -> None:
        wx, wy = self._c2w(event.x, event.y)
        self.hover_world_xy = (wx, wy)
        self.hover_cell_k = nearest_cell(self.node.cells_xy, wx, wy) if self.node.cells_xy else None

    def _on_mouse_leave(self, _event) -> None:
        self.hover_world_xy = None
        self.hover_cell_k = None

    def _on_cell_combo_selected(self, _event) -> None:
        k = self.combo_cell.get()
        if k in self.node.cells_xy:
            gx, gy = self.node.cells_xy[k]
            self._set_entries(gx, gy)
            self.node.send_goal_world(gx, gy)
            self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
            self.status_banner_text.set(f'[GOAL] Đã chọn ô đích ({k}) -> đang dẫn xe tới ({gx:.2f}, {gy:.2f})')

    def _set_entries(self, gx: float, gy: float) -> None:
        self.entry_x.delete(0, tk.END)
        self.entry_x.insert(0, f'{gx:.2f}')
        self.entry_y.delete(0, tk.END)
        self.entry_y.insert(0, f'{gy:.2f}')

    def _on_btn_go_goal(self) -> None:
        try:
            gx = float(self.entry_x.get())
            gy = float(self.entry_y.get())
            self.node.send_goal_world(gx, gy)
            self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
            self.status_banner_text.set(f'[GO] Đã gửi Điểm Đến ({gx:.2f}, {gy:.2f})!')
        except ValueError:
            self.status_banner_text.set('[!] Tọa độ X, Y không hợp lệ!')

    def _on_btn_clear_queue(self) -> None:
        self.node.waypoint_queue.clear()
        self.status_banner_text.set('[OK] Đã xóa danh sách điểm chờ (Multi-Stop Queue).')

    def _on_btn_replan(self) -> None:
        self.node.send_replan()
        self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
        self.status_banner_text.set('[REPLAN] Đã tính lại đường đi ngắn nhất từ vị trí hiện tại của xe!')

    def _on_btn_pause(self) -> None:
        self.node.toggle_pause()
        if self.node.paused:
            self.btn_pause.configure(text='▶  Tiếp tục chạy Tự Động (Auto)', bg='#059669')
            self.status_banner_text.set('[PAUSE] Đã tạm dừng xe — Có thể dùng phím WASD / Mũi tên để lái tay.')
        else:
            self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
            self.status_banner_text.set('[RESUME] Xe tiếp tục chạy tự hành về đích.')

    def _on_btn_reset_start(self) -> None:
        sx, sy, syaw = self.node.initial_start_pose
        self.node.teleport_robot_world(sx, sy, syaw)
        self.btn_pause.configure(text='||  Tạm dừng / Lái tay WASD (Pause)', bg='#d97706')
        self.status_banner_text.set(
            f'[RESET] Đã đưa xe về Điểm Xuất Phát ({sx:.2f}, {sy:.2f}) — Vết chạy trước đã lưu để so sánh!'
        )

    def _on_btn_clear_trail(self) -> None:
        rx, ry, _ = self.node.robot_world_pose
        self.node.trail_world_pts = [(rx, ry)]
        self.node.prev_trail_world_pts = []
        self.node.travelled_m = 0.0
        self.status_banner_text.set('[CLEAR] Đã xóa vết quỹ đạo trên bản đồ.')

    def _on_btn_save_map(self) -> None:
        try:
            pkg_share = get_package_share_directory('xe_tu_hanh')
            ws_root = os.path.abspath(os.path.join(pkg_share, '..', '..', '..', '..'))
            script = os.path.join(ws_root, 'src', 'xe_tu_hanh', 'scripts', 'save_map.sh')
            if os.path.isfile(script):
                subprocess.Popen(['bash', script, 'live_map'], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
                self.status_banner_text.set('[SLAM] Đang lưu bản đồ SLAM vào maps/live_map.{pgm,yaml}...')
            else:
                self.status_banner_text.set('[!] Không tìm thấy scripts/save_map.sh')
        except Exception as exc:
            self.status_banner_text.set(f'[!] Lỗi lưu bản đồ: {exc}')

    # ------------------------------------------------------------------
    # Canvas Rendering & Periodic ROS Spin
    # ------------------------------------------------------------------
    def _draw_map(self) -> None:
        c = self.canvas
        c.delete('all')

        # Find which cells belong to the planned route for subtle floor highlighting
        route_cells = set()
        if self.node.cells_xy and self.node.planned_world_pts:
            for wx, wy in self.node.planned_world_pts:
                ck = nearest_cell(self.node.cells_xy, wx, wy)
                if ck is not None:
                    route_cells.add(ck)

        # 1. Subtle coordinate grid
        for g in range(-4, 5):
            x1, y1 = self._w2c(g, -4.5)
            x2, y2 = self._w2c(g, 4.5)
            c.create_line(x1, y1, x2, y2, fill='#111a2e', width=1)
            x3, y3 = self._w2c(-4.5, g)
            x4, y4 = self._w2c(4.5, g)
            c.create_line(x3, y3, x4, y4, fill='#111a2e', width=1)

        # 2. Maze cell tiles, route shading & hover cell highlight
        half_cell = self.node.cell_size * 0.47
        for k, (wx, wy) in self.node.cells_xy.items():
            px0, py0 = self._w2c(wx - half_cell, wy + half_cell)
            px1, py1 = self._w2c(wx + half_cell, wy - half_cell)
            if k == self.hover_cell_k:
                c.create_rectangle(px0, py0, px1, py1, fill='#1e3a5f', outline='#38bdf8', width=1)
            elif k in route_cells:
                c.create_rectangle(px0, py0, px1, py1, fill='#072624', outline='#0d3b38', width=1)
            tx, ty = self._w2c(wx, wy)
            lbl_col = '#64748b' if (k in route_cells or k == self.hover_cell_k) else '#334155'
            c.create_text(tx, ty, text=k, fill=lbl_col, font=('Consolas', 8, 'bold'))

        # 3. Walls & Obstacles from SDF primitives
        for p in self.node.prims:
            name = p.get('name', '')
            is_wall = 'wall' in name or 'border' in name
            if p['kind'] == 'cyl':
                cx, cy = self._w2c(p['x'] - p['r'], p['y'] + p['r'])
                dx, dy = self._w2c(p['x'] + p['r'], p['y'] - p['r'])
                fill = '#475569' if 'pillar' in name else '#f59e0b'
                outline = '#94a3b8' if 'pillar' in name else '#fde68a'
                c.create_oval(cx, cy, dx, dy, fill=fill, outline=outline, width=1)
            else:
                hx, hy = p['sx'] * 0.5, p['sy'] * 0.5
                cs, sn = math.cos(p['yaw']), math.sin(p['yaw'])
                corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
                pts_px = []
                for lx, ly in corners:
                    wx = p['x'] + lx * cs - ly * sn
                    wy = p['y'] + lx * sn + ly * cs
                    pts_px.extend(self._w2c(wx, wy))
                fill = '#64748b' if is_wall else '#f97316'
                outline = '#94a3b8' if is_wall else '#fed7aa'
                c.create_polygon(*pts_px, fill=fill, outline=outline, width=1)

        # 3b. Optional SLAM OccupancyGrid occupied wall points (/map)
        if self.show_slam.get() and self.node.slam_occ_world_pts:
            for wx, wy in self.node.slam_occ_world_pts:
                spx, spy = self._w2c(wx, wy)
                c.create_rectangle(spx - 2, spy - 2, spx + 2, spy + 2, fill='#38bdf8', outline='')

        # 4. Previous Run Trajectory (purple dashed line for Run 1 vs Run 2 visual comparison)
        if self.show_prev_trail.get() and len(self.node.prev_trail_world_pts) >= 2:
            prev_px = []
            for wx, wy in self.node.prev_trail_world_pts:
                prev_px.extend(self._w2c(wx, wy))
            c.create_line(*prev_px, fill=self.ACCENT_PURPLE, width=2, dash=(5, 3), capstyle=tk.ROUND)

        # 5. Planned Shortest Route (glowing emerald line + waypoint dots)
        if len(self.node.planned_world_pts) >= 2:
            flat_pts = []
            for wx, wy in self.node.planned_world_pts:
                flat_pts.extend(self._w2c(wx, wy))
            c.create_line(*flat_pts, fill='#064e3b', width=8, capstyle=tk.ROUND, joinstyle=tk.ROUND)
            c.create_line(*flat_pts, fill=self.ACCENT_GREEN, width=3, capstyle=tk.ROUND, joinstyle=tk.ROUND)
            for wx, wy in self.node.planned_world_pts[1:-1]:
                px, py = self._w2c(wx, wy)
                c.create_oval(px - 3, py - 3, px + 3, py + 3, fill='#6ee7b7', outline='')

        # 6. Driven Trajectory Trail (sky-blue line)
        if len(self.node.trail_world_pts) >= 2:
            trail_px = []
            for wx, wy in self.node.trail_world_pts:
                trail_px.extend(self._w2c(wx, wy))
            c.create_line(*trail_px, fill='#38bdf8', width=2, capstyle=tk.ROUND)

        # 7. Multi-Stop Queued Waypoints (W1, W2, ...)
        if self.node.waypoint_queue:
            prev_w = self.node.goal_world_xy
            for idx, (qwx, qwy, _) in enumerate(self.node.waypoint_queue, start=1):
                qpx, qpy = self._w2c(qwx, qwy)
                if prev_w is not None:
                    p0x, p0y = self._w2c(prev_w[0], prev_w[1])
                    c.create_line(p0x, p0y, qpx, qpy, fill=self.ACCENT_AMBER, width=2, dash=(4, 3))
                c.create_oval(qpx - 9, qpy - 9, qpx + 9, qpy + 9, fill='#d97706', outline='#fef3c7', width=2)
                c.create_text(qpx, qpy, text=str(idx), fill='#ffffff', font=('Segoe UI', 8, 'bold'))
                prev_w = (qwx, qwy)

        # 8. Live 360-deg LiDAR Scan Overlay (/scan)
        rx, ry, ryaw = self.node.robot_world_pose
        rpx, rpy = self._w2c(rx, ry)
        if self.show_lidar.get() and self.node.lidar_world_pts:
            for idx, (lwx, lwy) in enumerate(self.node.lidar_world_pts):
                lpx, lpy = self._w2c(lwx, lwy)
                if idx % 3 == 0:
                    c.create_line(rpx, rpy, lpx, lpy, fill='#172554', width=1)
                c.create_oval(lpx - 2, lpy - 2, lpx + 2, lpy + 2, fill='#fde047', outline='')

        # 9. Start Pad (Green ring)
        sx, sy, _ = self.node.active_start_pose
        spx, spy = self._w2c(sx, sy)
        c.create_oval(spx - 11, spy - 11, spx + 11, spy + 11, fill='#059669', outline='#a7f3d0', width=2)
        c.create_text(spx, spy, text='S', fill='#ffffff', font=('Segoe UI', 8, 'bold'))

        # 10. Goal Beacon (Red target ring)
        if self.node.goal_world_xy is not None:
            gx, gy = self.node.goal_world_xy
            gpx, gpy = self._w2c(gx, gy)
            c.create_oval(gpx - 15, gpy - 15, gpx + 15, gpy + 15, outline=self.ACCENT_RED, width=2)
            c.create_oval(gpx - 9, gpy - 9, gpx + 9, gpy + 9, fill=self.ACCENT_RED, outline='#fecdd3', width=2)
            c.create_text(gpx, gpy, text='G', fill='#ffffff', font=('Segoe UI', 8, 'bold'))

        # 11. 4-Wheeled Robot Chassis + LiDAR Turret + Heading Arrow
        cs, sn = math.cos(ryaw), math.sin(ryaw)
        for wx_off, wy_off in [(0.11, 0.13), (0.11, -0.13), (-0.11, 0.13), (-0.11, -0.13)]:
            w_pts = []
            for lx, ly in [(-0.05, -0.025), (0.05, -0.025), (0.05, 0.025), (-0.05, 0.025)]:
                px_w = rx + (wx_off + lx) * cs - (wy_off + ly) * sn
                py_w = ry + (wx_off + lx) * sn + (wy_off + ly) * cs
                w_pts.extend(self._w2c(px_w, py_w))
            c.create_polygon(*w_pts, fill='#0f172a', outline='#94a3b8', width=1)

        hx, hy = 0.16, 0.11
        body_px = []
        for lx, ly in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]:
            body_px.extend(self._w2c(rx + lx * cs - ly * sn, ry + lx * sn + ly * cs))
        c.create_polygon(*body_px, fill='#0284c7', outline='#e0f2fe', width=2)
        c.create_oval(rpx - 4, rpy - 4, rpx + 4, rpy + 4, fill='#0f172a', outline='#38bdf8', width=1)
        tip_x, tip_y = self._w2c(rx + 0.29 * cs, ry + 0.29 * sn)
        c.create_line(rpx, rpy, tip_x, tip_y, fill='#38bdf8', width=3, arrow=tk.LAST)

        # 12. Hover coordinate HUD overlay in top-left of canvas
        if self.hover_world_xy is not None:
            hwx, hwy = self.hover_world_xy
            cell_txt = f' | ô ({self.hover_cell_k})' if self.hover_cell_k else ''
            hud = f'Con trỏ: ({hwx:+.2f}m, {hwy:+.2f}m){cell_txt}'
            c.create_rectangle(8, 8, 260, 30, fill='#0f172a', outline='#334155', width=1)
            c.create_text(16, 19, anchor='w', text=hud, fill='#cbd5e1', font=('Consolas', 9))

    def _update_labels(self) -> None:
        rx, ry, ryaw = self.node.robot_world_pose
        self.lbl_pose.configure(text=f'({rx:.2f}, {ry:.2f}, {math.degrees(ryaw):.0f}°)')

        st = self.node.avoid_state
        st_short = st.split('(')[0].strip() if '(' in st else st
        if self.node.paused:
            st_short = 'PAUSED (Lái tay WASD)'
        st_color = (
            self.ACCENT_GREEN if 'GOAL_REACHED' in st_short
            else self.ACCENT_AMBER if ('TURN' in st_short or 'PAUSED' in st_short)
            else self.ACCENT_RED if ('RECOVER' in st_short or 'LOST' in st_short)
            else self.ACCENT_BLUE
        )
        self.lbl_state.configure(text=st_short[:22], fg=st_color)

        cls_raw = self.node.cnn_class
        if ':' in cls_raw:
            lbl, conf = cls_raw.split(':', 1)
            try:
                cls_txt = f'{lbl} ({float(conf) * 100:.0f}%)'
            except ValueError:
                cls_txt = cls_raw
        else:
            lbl, cls_txt = cls_raw, cls_raw
        cls_color = self.ACCENT_RED if lbl == 'person' else self.ACCENT_AMBER if lbl != 'none' else self.FG_MUTED
        self.lbl_cnn.configure(text=cls_txt, fg=cls_color)

        if self.node.goal_world_xy is not None:
            d_goal = math.hypot(rx - self.node.goal_world_xy[0], ry - self.node.goal_world_xy[1])
            self.lbl_dist.configure(
                text='ĐÃ TỚI ĐÍCH ✓' if self.node.goal_reached else f'{d_goal:.2f} m',
                fg=self.ACCENT_GREEN if self.node.goal_reached else self.ACCENT_AMBER,
            )
        else:
            self.lbl_dist.configure(text='-- m', fg=self.FG_MUTED)

        trav = self.node.travelled_m
        opt = self.node.optimal_m
        self.lbl_route.configure(text=f'{trav:.2f} / {opt:.2f} m')
        slam_str = f' | SLAM {self.node.slam_free_ratio:.0f}%' if self.node.slam_free_ratio > 0.1 else ''
        if opt > 0.1 and trav > 0.2:
            ratio = min(1.0, opt / trav) * 100.0
            self.lbl_eff.configure(text=f'{ratio:.0f}% (Tối ưu){slam_str}')
        else:
            self.lbl_eff.configure(text=f'-- %{slam_str}')

        if self.node.waypoint_queue:
            tags = ' -> '.join(t for _, _, t in list(self.node.waypoint_queue)[:3])
            more = f' (+{len(self.node.waypoint_queue) - 3})' if len(self.node.waypoint_queue) > 3 else ''
            self.lbl_waypoints.configure(text=f'Tiếp theo: {tags}{more}', fg=self.ACCENT_AMBER)
        else:
            self.lbl_waypoints.configure(text='Hàng đợi (Ctrl+Click): Trống', fg=self.FG_MUTED)

        if self.node.run_history:
            lines = []
            first_eff = self.node.run_history[0]['eff']
            for r in self.node.run_history[-4:]:
                diff = r['eff'] - first_eff
                cmp_txt = ''
                if r['idx'] > 1:
                    cmp_txt = f' ({diff:+.0f}% vs L1)'
                lines.append(
                    f"Lần #{r['idx']} [{r['route']}]: {r['travel_m']:.2f}/{r['opt_m']:.2f}m "
                    f"({r['dur_s']:.1f}s) -> {r['eff']:.0f}%{cmp_txt}"
                )
            self.lbl_hist_summary.configure(text='\n'.join(lines), fg=self.FG_TEXT)

    def _tick(self) -> None:
        if not rclpy.ok():
            return
        for _ in range(6):
            rclpy.spin_once(self.node, timeout_sec=0.0)
        self.node.update_robot_pose_from_tf()
        self._draw_map()
        self._update_labels()
        self.root.after(60, self._tick)

    def run(self) -> None:
        self.root.mainloop()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = ControlPanelNode()
    try:
        gui = ControlPanelGUI(node)
        gui.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
