#!/usr/bin/env python3
"""Node A: Vectorized LiDAR Obstacle Avoidance & Goal Following (`avoid_obstacle.py`)."""

from collections import deque
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
import tf2_ros
from xe_tu_hanh.world_geometry import nearest_cell, normalize_angle, plan_cell_path, quat_to_yaw

VALID_LABELS = {'none', 'box', 'cylinder', 'person', 'vehicle'}
_CAND_RAD = np.radians(np.arange(-40, 44, 4, dtype=np.float32))
_PARAM_DEFAULTS = {
    'lidar_offset_x': 0.0, 'front_edge_offset': 0.16, 'side_edge_offset': 0.12, 'rear_edge_offset': 0.15,
    'scan_range_min': 0.05, 'scan_range_max': 12.0,
    'front_angle_deg': 16.0, 'side_angle_min_deg': 16.0, 'side_angle_max_deg': 100.0,
    'rear_angle_deg': 145.0, 'emergency_angle_deg': 60.0,
    'max_linear_speed': 1.65, 'min_linear_speed': 0.35, 'turn_angular_speed': 2.60, 'turn_linear_speed': 0.0,
    'max_linear_accel': 4.50, 'max_angular_accel': 10.00,
    'emergency_stop_dist': 0.20, 'rear_safe_dist': 0.18, 'both_sides_narrow_dist': 0.22,
    'side_repel_dist': 0.52, 'side_repel_gain': 1.05, 'both_sides_open_dist': 0.62, 'same_turn_streak_limit': 2,
    'max_turn_duration_sec': 5.0, 'stuck_window_sec': 5.5, 'stuck_min_moved_m': 0.18,
    'recover_backup_speed': 0.18, 'recover_backup_duration_sec': 1.0,
    'recover_turn_speed': 1.25, 'recover_turn_duration_sec': 1.35, 'max_consecutive_recovers': 5,
    'scan_timeout': 0.50, 'watchdog_rate_hz': 10.0,
    'class_timeout_sec': 1.0, 'min_confidence': 0.60,
    'none_slowdown_dist': 0.90, 'none_turn_enter_dist': 0.26, 'none_turn_exit_dist': 0.48,
    'box_slowdown_dist': 0.95, 'box_turn_enter_dist': 0.28, 'box_turn_exit_dist': 0.50,
    'cylinder_slowdown_dist': 0.95, 'cylinder_turn_enter_dist': 0.28, 'cylinder_turn_exit_dist': 0.50,
    'person_slowdown_dist': 1.35, 'person_turn_enter_dist': 0.32, 'person_turn_exit_dist': 0.55, 'person_stop_dist': 0.45,
    'vehicle_slowdown_dist': 1.25, 'vehicle_turn_enter_dist': 0.32, 'vehicle_turn_exit_dist': 0.55,
    'vehicle_motion_speed_thresh': 0.15,
    'maze_explore_mode': True, 'maze_cell_pitch': 1.40,
    'min_alt_turn_clearance': 0.45, 'loop_window_sec': 14.0, 'loop_min_travel_m': 2.20, 'loop_max_net_disp_m': 0.55,
    'emerg_reverse_speed': 0.14, 'max_linear_clamp': 2.20, 'max_angular_clamp': 4.50,
    'follow_path': True, 'goal_tolerance': 0.35,
}


class AvoidObstacleNode(Node):
    """3-state obstacle avoidance state machine with vectorized LiDAR & CNN class modulation."""

    def __init__(self) -> None:
        super().__init__('avoid_obstacle')
        for k, v in _PARAM_DEFAULTS.items():
            self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in _PARAM_DEFAULTS}

        # Cache all parameters once (avoid per-scan ROS parameter lookups)
        self.lidar_ox = float(p['lidar_offset_x'])
        self.front_edge = float(p['front_edge_offset']) - self.lidar_ox
        self.rear_edge = float(p['rear_edge_offset']) + self.lidar_ox
        self.side_edge = float(p['side_edge_offset'])
        self.r_min = float(p['scan_range_min'])
        self.r_max = float(p['scan_range_max'])
        self.front_rad = math.radians(float(p['front_angle_deg']))
        self.side_min_rad = math.radians(float(p['side_angle_min_deg']))
        self.side_max_rad = math.radians(float(p['side_angle_max_deg']))
        self.rear_rad = math.radians(float(p['rear_angle_deg']))
        self.emerg_rad = math.radians(float(p['emergency_angle_deg']))

        self.max_lin_base = float(p['max_linear_speed'])
        self.min_lin_base = float(p['min_linear_speed'])
        self.turn_ang_base = float(p['turn_angular_speed'])
        self.turn_lin = float(p['turn_linear_speed'])
        self.max_lin_acc = float(p['max_linear_accel'])
        self.max_ang_acc = float(p['max_angular_accel'])
        self.lin_clamp = float(p['max_linear_clamp'])
        self.ang_clamp = float(p['max_angular_clamp'])

        self.emerg_stop_dist = float(p['emergency_stop_dist'])
        self.emerg_rev_spd = float(p['emerg_reverse_speed'])
        self.rear_safe_dist = float(p['rear_safe_dist'])
        self.narrow_dist = float(p['both_sides_narrow_dist'])
        self.side_repel_dist = float(p['side_repel_dist'])
        self.side_repel_gain = float(p['side_repel_gain'])
        self.open_dist = float(p['both_sides_open_dist'])
        self.streak_limit = int(p['same_turn_streak_limit'])
        self.alt_clearance = float(p['min_alt_turn_clearance'])

        self.max_turn_dur = float(p['max_turn_duration_sec'])
        self.stuck_window = float(p['stuck_window_sec'])
        self.stuck_min_moved = float(p['stuck_min_moved_m'])
        self.rec_back_spd = float(p['recover_backup_speed'])
        self.rec_back_dur = float(p['recover_backup_duration_sec'])
        self.rec_turn_spd = float(p['recover_turn_speed'])
        self.rec_turn_dur = float(p['recover_turn_duration_sec'])
        self.max_recovers = int(p['max_consecutive_recovers'])

        self.scan_timeout = float(p['scan_timeout'])
        self.class_timeout = float(p['class_timeout_sec'])
        self.min_conf = float(p['min_confidence'])
        self.cls_thresh: Dict[str, Tuple[float, float, float]] = {
            c: (float(p[f'{c}_slowdown_dist']), float(p[f'{c}_turn_enter_dist']), float(p[f'{c}_turn_exit_dist']))
            for c in VALID_LABELS
        }
        self.person_stop = float(p['person_stop_dist'])
        self.veh_thresh = float(p['vehicle_motion_speed_thresh'])
        self.maze_mode = bool(p['maze_explore_mode'])
        self.loop_win = float(p['loop_window_sec'])
        self.loop_min_travel = float(p['loop_min_travel_m'])
        self.loop_max_disp = float(p['loop_max_net_disp_m'])
        self.follow_path = bool(p['follow_path'])
        self.goal_tol_sq = float(p['goal_tolerance']) ** 2

        # State machine & tracking
        self.state = 'FORWARD'
        self.state_enter_time: Optional[float] = None
        self.turn_dir = 1
        self.same_turn_streak = 0
        self.consecutive_recovers = 0
        self.recover_turn_dir = 1
        self.min_turn_until = 0.0
        self.target_turn_yaw: Optional[float] = None
        self.speed_scale = 1.0

        self.prev_cmd_lin = 0.0
        self.prev_cmd_ang = 0.0
        self.prev_scan_time: Optional[float] = None
        self.prev_front_dist: Optional[float] = None
        self.last_scan_sim: Optional[float] = None
        self.last_scan_wall: Optional[float] = None
        self.scan_lost = False

        self.odom_history: deque = deque(maxlen=220)
        self.current_odom_xy: Optional[Tuple[float, float]] = None
        self.current_odom_yaw = 0.0
        self.last_loop_escape = -20.0

        # City graph & cached path
        self.graph_loaded = False
        self.cells_xy: Dict[str, Tuple[float, float]] = {}
        self.adj: Dict[str, List[str]] = {}
        self.start_pose = (0.0, 0.0, 0.0)
        self._start_cos = 1.0
        self._start_sin = 0.0
        self.goal_world_xy: Optional[Tuple[float, float]] = None
        self.goal_cell: Optional[str] = None
        self.cached_leg_keys: List[str] = []
        self.goal_reached = True
        self.paused = False
        self.gz_world_pose: Optional[Tuple[float, float, float]] = None
        self.pose_hold_until = 0.0
        self.goal_check_after = 0.0

        # Scan geometry cache (initialized on first LaserScan)
        self._scan_sig: Optional[Tuple[int, float, float]] = None
        self._angles: Optional[np.ndarray] = None
        self._edge_off: Optional[np.ndarray] = None
        self._masks: Dict[str, np.ndarray] = {}

        # CNN state
        self.raw_label = 'none'
        self.raw_conf = 1.0
        self.last_class_time: Optional[float] = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/avoid_state', 10)
        self.goal_reached_pub = self.create_publisher(Bool, '/goal_reached', latched)

        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(TFMessage, '/world/dynamic_pose', self.on_dynamic_pose, 10)
        self.create_subscription(String, '/obstacle_class', self.on_obstacle_class, 10)
        self.create_subscription(PoseStamped, '/goal', self.on_goal, latched)
        self.create_subscription(Path, '/planned_path', self.on_planned_path, latched)
        self.create_subscription(String, '/control_cmd', self.on_control_cmd, 10)

        rate = max(5.0, float(p['watchdog_rate_hz']))
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / rate, self._watchdog_cb, clock=self.steady_clock)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _ensure_graph(self) -> None:
        if self.graph_loaded:
            return
        self.graph_loaded = True
        try:
            path = os.path.join(get_package_share_directory('xe_tu_hanh'), 'maps', 'current_scenario_info.json')
            if os.path.isfile(path):
                with open(path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                sp = info.get('start_pose') or info.get('start') or {}
                sx, sy, syaw = float(sp.get('x', 0.0)), float(sp.get('y', 0.0)), float(sp.get('yaw', 0.0))
                self.start_pose = (sx, sy, syaw)
                self._start_cos, self._start_sin = math.cos(syaw), math.sin(syaw)
                if 'cells' in info and 'adjacency' in info:
                    self.cells_xy = {f"{c['r']},{c['c']}": (float(c['x']), float(c['y'])) for c in info['cells']}
                    self.adj = {k: list(v) for k, v in info['adjacency'].items()}
        except Exception:
            pass

    def _odom_to_world(self, ox: float, oy: float, oyaw: float) -> Tuple[float, float, float]:
        sx, sy, syaw = self.start_pose
        return (sx + ox * self._start_cos - oy * self._start_sin,
                sy + ox * self._start_sin + oy * self._start_cos,
                normalize_angle(syaw + oyaw))

    def _get_world_pose(self) -> Optional[Tuple[float, float, float]]:
        self._ensure_graph()
        if self.gz_world_pose is not None:
            return self.gz_world_pose
        try:
            if self.tf_buffer.can_transform('world', 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform('world', 'base_link', rclpy.time.Time())
                q = t.transform.rotation
                return float(t.transform.translation.x), float(t.transform.translation.y), quat_to_yaw(q.x, q.y, q.z, q.w)
        except Exception:
            pass
        if self.current_odom_xy is None:
            return None
        return self._odom_to_world(self.current_odom_xy[0], self.current_odom_xy[1], self.current_odom_yaw)

    def _init_scan_cache(self, n: int, ang_min: float, ang_inc: float) -> None:
        self._scan_sig = (n, ang_min, ang_inc)
        ang = ang_min + np.arange(n, dtype=np.float32) * ang_inc
        ca = np.cos(ang)
        sa = np.abs(np.sin(ang))
        lx = np.where(ca >= 0.0, self.front_edge, self.rear_edge)
        edge = np.minimum(lx / np.maximum(np.abs(ca), 1e-3), self.side_edge / np.maximum(sa, 1e-3))
        self._angles = ang
        self._edge_off = edge.astype(np.float32)
        abs_a = np.abs(ang)
        self._masks = {
            'front': abs_a <= self.front_rad,
            'left': (ang > self.side_min_rad) & (ang <= self.side_max_rad),
            'right': (ang >= -self.side_max_rad) & (ang < -self.side_min_rad),
            'rear': abs_a >= self.rear_rad,
            'emerg': abs_a <= self.emerg_rad,
            'fl45': (ang >= math.radians(24.0)) & (ang <= math.radians(52.0)),
            'fr45': (ang >= math.radians(-52.0)) & (ang <= math.radians(-24.0)),
            'l90': (ang >= math.radians(72.0)) & (ang <= math.radians(104.0)),
            'r90': (ang >= math.radians(-104.0)) & (ang <= math.radians(-72.0)),
            'steer': abs_a <= 1.40,
        }

    def _preprocess_scan(self, msg: LaserScan):
        n = len(msg.ranges)
        sig = (n, msg.angle_min, msg.angle_increment)
        if sig != self._scan_sig:
            self._init_scan_cache(n, msg.angle_min, msg.angle_increment)
        raw = np.asarray(msg.ranges, dtype=np.float32)
        valid = raw >= self.r_min
        r = np.where(np.isfinite(raw) & (raw <= self.r_max), raw, self.r_max)
        ed = np.maximum(0.0, r - self._edge_off)

        def smin(name: str) -> float:
            vals = ed[self._masks[name] & valid]
            return float(vals.min()) if vals.size else self.r_max

        def smed(name: str, default: float = self.r_max) -> float:
            vals = ed[self._masks[name] & valid]
            return float(np.median(vals)) if vals.size else default

        return smin('front'), smed('left'), smed('right'), smin('rear'), smin('emerg'), valid, ed, smed

    def _find_clear_steer_angle(self, valid: np.ndarray, ed: np.ndarray, goal_rel_yaw: float) -> Tuple[float, float]:
        sel = self._masks['steer'] & valid & (ed < 2.6)
        r_e = ed[sel]
        a = self._angles[sel]
        goal_clamp = max(-0.75, min(0.75, goal_rel_yaw))

        if r_e.size == 0:
            return goal_rel_yaw, 2.2

        # Fast check along goal heading first
        da = a - goal_clamp
        m = np.abs(da) < 1.15
        if np.any(m):
            re_m = r_e[m]
            da_m = da[m]
            fwd = re_m * np.cos(da_m)
            hit = (fwd > 0.0) & ((re_m + 0.12) * np.abs(np.sin(da_m)) < 0.19)
            c_goal = float(min(2.2, float(fwd[hit].min()))) if np.any(hit) else 2.2
        else:
            c_goal = 2.2
        if c_goal >= 1.10:
            return goal_rel_yaw, c_goal

        # Vectorized sweep over all 21 candidate steering angles simultaneously
        da_mat = a[:, None] - _CAND_RAD[None, :]
        re_col = r_e[:, None]
        fwd_mat = re_col * np.cos(da_mat)
        hit_mat = (np.abs(da_mat) < 1.15) & (fwd_mat > 0.0) & ((re_col + 0.12) * np.abs(np.sin(da_mat)) < 0.19)
        cl = np.where(hit_mat, fwd_mat, 2.2).min(axis=0)
        pen = 3.5 * np.maximum(0.0, 0.85 - cl)
        scores = 1.8 * np.abs(_CAND_RAD - goal_clamp) + 0.35 * np.abs(_CAND_RAD) - 0.15 * np.minimum(cl, 1.35) + pen
        scores = np.where((cl < 0.50) & (cl < c_goal), 1e9, scores)
        best_i = int(np.argmin(scores))
        if scores[best_i] >= 1e8:
            return goal_clamp, c_goal
        return float(_CAND_RAD[best_i]), float(cl[best_i])

    # ---------------------------------------------------------------- callbacks
    def _watchdog_cb(self) -> None:
        if self.last_scan_wall is None:
            return
        wall_el = time.monotonic() - self.last_scan_wall
        now_sim = self._now_sec()
        sim_el = (now_sim - self.last_scan_sim) if (self.last_scan_sim is not None and now_sim > self.last_scan_sim) else 0.0
        el = max(wall_el, sim_el)
        if el > self.scan_timeout:
            self.scan_lost = True
            self.prev_cmd_lin = self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data=f'SCAN_LOST_STOP (elapsed={el:.2f}s)'))

    def on_dynamic_pose(self, msg: TFMessage) -> None:
        if msg.transforms and time.monotonic() >= self.pose_hold_until:
            tr = msg.transforms[0].transform
            q = tr.rotation
            self.gz_world_pose = (float(tr.translation.x), float(tr.translation.y),
                                  quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w)))

    def on_odom(self, msg: Odometry) -> None:
        t = self._now_sec()
        if t <= 0.0:
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        self.current_odom_xy, self.current_odom_yaw = (x, y), yaw
        wpose = self._get_world_pose()
        wx, wy, wyaw = wpose if wpose is not None else (x, y, yaw)
        self.odom_history.append((t, wx, wy, wyaw))

        if (not self.goal_reached and self.follow_path and self.goal_world_xy is not None
                and time.monotonic() >= self.goal_check_after):
            dx, dy = wx - self.goal_world_xy[0], wy - self.goal_world_xy[1]
            if dx * dx + dy * dy <= self.goal_tol_sq:
                self.goal_reached = True
                self.goal_reached_pub.publish(Bool(data=True))

    def on_obstacle_class(self, msg: String) -> None:
        text = msg.data.strip()
        if ':' not in text:
            return
        label, conf_s = text.split(':', 1)
        label = label.strip().lower()
        if label not in VALID_LABELS:
            return
        try:
            conf = float(conf_s.strip())
        except ValueError:
            return
        self.raw_label, self.raw_conf = label, conf
        self.last_class_time = self._now_sec()

    def _reset_leg(self, force_forward: bool = False) -> None:
        was_reached = self.goal_reached
        self.goal_reached = False
        self.target_turn_yaw = None
        self.odom_history.clear()
        self.goal_check_after = time.monotonic() + 0.50
        if was_reached:
            self.goal_reached_pub.publish(Bool(data=False))
        if (force_forward or was_reached) and self.state != 'FORWARD':
            self._transition('FORWARD', self._now_sec())

    def on_goal(self, msg: PoseStamped) -> None:
        self._ensure_graph()
        if float(msg.pose.position.z) < -0.5:
            self.goal_world_xy = self.goal_cell = None
            self.cached_leg_keys = []
            self.goal_reached = True
            self.target_turn_yaw = None
            self.prev_cmd_lin = self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            return
        gx, gy = float(msg.pose.position.x), float(msg.pose.position.y)
        new_xy = (gx, gy) if (msg.header.frame_id or 'map').strip() == 'world' else self._odom_to_world(gx, gy, 0.0)[:2]
        changed = (self.goal_world_xy is None
                   or (new_xy[0] - self.goal_world_xy[0]) ** 2 + (new_xy[1] - self.goal_world_xy[1]) ** 2 > 0.0025)
        self.goal_world_xy = new_xy
        self.goal_cell = nearest_cell(self.cells_xy, new_xy[0], new_xy[1]) if self.cells_xy else None
        if changed or self.goal_reached:
            self._reset_leg(force_forward=True)

    def on_planned_path(self, msg: Path) -> None:
        self._ensure_graph()
        is_world = (msg.header.frame_id or 'map').strip() == 'world'
        keys: List[str] = []
        for ps in msg.poses:
            px, py = float(ps.pose.position.x), float(ps.pose.position.y)
            wx, wy = (px, py) if is_world else self._odom_to_world(px, py, 0.0)[:2]
            if self.cells_xy:
                pk = nearest_cell(self.cells_xy, wx, wy)
                if pk and (not keys or keys[-1] != pk):
                    keys.append(pk)
                    if pk == self.goal_cell and len(keys) >= 2:
                        break
        self.cached_leg_keys = keys

    def on_control_cmd(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            payload = {'action': msg.data.strip()}
        act = str(payload.get('action', '')).lower()
        if act in ('pause', 'resume', 'toggle_pause'):
            self.paused = True if act == 'pause' else (False if act == 'resume' else not self.paused)
            if self.paused:
                self.prev_cmd_lin = self.prev_cmd_ang = 0.0
                self.cmd_pub.publish(Twist())
                self.state_pub.publish(String(data='PAUSED'))
        elif act == 'set_speed':
            self.speed_scale = max(0.4, min(2.0, float(payload.get('scale', 1.0))))
        elif act in ('replan', 'reset', 'set_start'):
            is_tp = act in ('reset', 'set_start')
            if is_tp:
                self._ensure_graph()
                self.gz_world_pose = (
                    float(payload.get('x', self.start_pose[0])),
                    float(payload.get('y', self.start_pose[1])),
                    float(payload.get('yaw', self.start_pose[2])),
                )
                self.pose_hold_until = time.monotonic() + 0.35
            self._reset_leg(force_forward=is_tp)

    # ---------------------------------------------------------------- guidance & helpers
    def _route_guidance(self, pose: Tuple[float, float, float]) -> Optional[Tuple[float, float, str]]:
        if not self.follow_path or not self.cells_xy or self.goal_world_xy is None:
            return None
        wx, wy, _ = pose
        best_k = nearest_cell(self.cells_xy, wx, wy)
        if best_k is None:
            return None
        cx, cy = self.cells_xy[best_k]
        best_d = math.hypot(wx - cx, wy - cy)
        gx, gy = self.goal_world_xy
        goal_k = self.goal_cell or nearest_cell(self.cells_xy, gx, gy)

        route = None
        if self.cached_leg_keys and best_k in self.cached_leg_keys:
            idx = self.cached_leg_keys.index(best_k)
            if idx + 1 < len(self.cached_leg_keys):
                route = self.cached_leg_keys[idx:]
        if route is None and goal_k is not None:
            route = plan_cell_path(self.adj, best_k, goal_k)

        if route is not None and len(route) >= 2:
            nx, ny = self.cells_xy[route[1]]
            dx01, dy01 = nx - cx, ny - cy
            d01 = max(1e-3, math.hypot(dx01, dy01))
            ux, uy = dx01 / d01, dy01 / d01
            along = (wx - cx) * ux + (wy - cy) * uy
            cross = abs((wx - cx) * (-uy) + (wy - cy) * ux)

            if cross > 0.32 and best_d > 0.32:
                for nb in self.adj.get(best_k, ()):
                    if nb == route[1]:
                        continue
                    bx, by = self.cells_xy[nb]
                    if abs((cx - bx) * ux + (cy - by) * uy) < 0.20 and (wx - cx) * (bx - cx) + (wy - cy) * (by - cy) > 0.20 * d01:
                        return math.atan2(cy - wy, cx - wx), best_d, best_k

            s_ahead = max(0.0, along) + 1.05
            if s_ahead <= d01 or len(route) < 3:
                s_c = min(d01, s_ahead)
                tx, ty = cx + ux * s_c, cy + uy * s_c
            else:
                n2x, n2y = self.cells_xy[route[2]]
                tx, ty = (cx + ux * s_ahead, cy + uy * s_ahead) if (n2x - nx) * ux + (n2y - ny) * uy > 0.50 * d01 else (nx, ny)
            return math.atan2(ty - wy, tx - wx), best_d, route[1]

        if route is not None:
            return math.atan2(gy - wy, gx - wx), best_d, goal_k or best_k
        return None

    def _resolve_class(self, now: float) -> str:
        if self.last_class_time is None or (now - self.last_class_time) > self.class_timeout or self.raw_label == 'none':
            return 'none'
        return 'box' if self.raw_conf < self.min_conf else self.raw_label

    def _choose_turn_dir(self, left_d: float, right_d: float, pose: Optional[Tuple[float, float, float]],
                         guidance: Optional[Tuple[float, float, str]], smed) -> int:
        self.target_turn_yaw = None
        if self.maze_mode and pose is not None and guidance is not None:
            des_yaw, cell_d, _ = guidance
            diff = normalize_angle(des_yaw - pose[2])
            if abs(diff) >= 0.65 and cell_d <= 0.45:
                if abs(diff) >= 2.3:
                    self.target_turn_yaw = des_yaw
                    self.same_turn_streak = 1
                    return 1 if left_d >= right_d else -1
                if diff > 0.0 and (smed('l90', 0.0) >= 0.58 or left_d >= 0.45):
                    self.target_turn_yaw = des_yaw
                    self.same_turn_streak = 1
                    return 1
                if diff < 0.0 and (smed('r90', 0.0) >= 0.58 or right_d >= 0.45):
                    self.target_turn_yaw = des_yaw
                    self.same_turn_streak = 1
                    return -1

        pref = 1 if left_d >= right_d else -1
        opp = right_d if pref > 0 else left_d
        if (pref == self.turn_dir and (
                (left_d >= self.open_dist and right_d >= self.open_dist and self.same_turn_streak >= self.streak_limit)
                or (self.same_turn_streak >= self.streak_limit + 2 and opp >= self.alt_clearance))):
            self.same_turn_streak = 1
            return -pref
        self.same_turn_streak = (self.same_turn_streak + 1) if pref == self.turn_dir else 1
        return pref

    def _is_stuck(self, now: float) -> bool:
        if not self.odom_history or self.current_odom_xy is None:
            return False
        ox = oy = None
        for t, x, y, _ in self.odom_history:
            if (now - t) >= self.stuck_window:
                ox, oy = x, y
            else:
                break
        if ox is None:
            return False
        lx, ly = self.odom_history[-1][1], self.odom_history[-1][2]
        return math.hypot(lx - ox, ly - oy) < self.stuck_min_moved

    def _is_looping(self, now: float) -> bool:
        if (now - self.last_loop_escape) < 10.0 or len(self.odom_history) < 20:
            return False
        pts = [e for e in self.odom_history if (now - e[0]) <= self.loop_win]
        if len(pts) < 15 or (pts[-1][0] - pts[0][0]) < self.loop_win * 0.85:
            return False
        plen = cum_yaw = 0.0
        for i in range(1, len(pts)):
            step = math.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2])
            if step < 0.8:
                plen += step
            cum_yaw += normalize_angle(pts[i][3] - pts[i - 1][3])
        disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        return ((plen >= self.loop_min_travel and disp < self.loop_max_disp)
                or (plen >= self.loop_min_travel * 0.8 and abs(cum_yaw) >= 2.15 * math.pi and disp < self.loop_max_disp * 1.45))

    def _transition(self, new_state: str, now: float) -> None:
        if new_state != self.state:
            self.state = new_state
            self.state_enter_time = now
            if new_state == 'RECOVER':
                self.odom_history.clear()

    # ---------------------------------------------------------------- main scan loop
    def on_scan(self, msg: LaserScan) -> None:
        now = self._now_sec()
        if now <= 0.0:
            now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.scan_lost = False
        self.last_scan_sim = now
        self.last_scan_wall = time.monotonic()

        if self.paused or self.goal_reached:
            self.prev_cmd_lin = self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data='PAUSED' if self.paused else 'GOAL_REACHED'))
            return

        if self.state_enter_time is None:
            self.state_enter_time = now
        dt = min(0.5, now - self.prev_scan_time) if (self.prev_scan_time is not None and now - self.prev_scan_time > 1e-4) else 0.1
        self.prev_scan_time = now

        front_d, left_d, right_d, rear_d, emerg_d, valid, ed, smed = self._preprocess_scan(msg)
        cls_name = self._resolve_class(now)
        slow_d, enter_d, exit_d = self.cls_thresh[cls_name]

        max_lin = self.max_lin_base * self.speed_scale
        min_lin = self.min_lin_base * min(1.3, self.speed_scale)
        turn_ang = self.turn_ang_base * min(1.4, self.speed_scale)

        front_rate = abs((front_d - self.prev_front_dist) / dt + self.prev_cmd_lin) if self.prev_front_dist is not None else 0.0
        self.prev_front_dist = front_d

        person_wait = (not self.maze_mode and cls_name == 'person'
                       and front_d < self.person_stop and emerg_d >= self.emerg_stop_dist)
        vehicle_wait = (not self.maze_mode and cls_name == 'vehicle'
                        and front_d < slow_d and front_rate > self.veh_thresh and emerg_d >= self.emerg_stop_dist)

        target_lin = target_ang = 0.0
        sub_status = ''
        elapsed = now - self.state_enter_time
        pose = self._get_world_pose() if self.maze_mode else None
        guidance = self._route_guidance(pose) if pose is not None else None

        if self.state == 'FORWARD':
            if left_d < self.narrow_dist and right_d < self.narrow_dist and front_d < enter_d:
                self.consecutive_recovers = 1
                self.recover_turn_dir = 1 if left_d >= right_d else -1
                self._transition('RECOVER', now)
            elif not person_wait and not vehicle_wait and self._is_stuck(now):
                self.consecutive_recovers += 1
                self.recover_turn_dir = 1 if left_d >= right_d else -1
                self._transition('RECOVER', now)
            elif not person_wait and not vehicle_wait and self._is_looping(now):
                self.last_loop_escape = now
                self.odom_history.clear()
                self.turn_dir = (-self.turn_dir if (right_d if self.turn_dir > 0 else left_d) >= self.narrow_dist
                                 else (1 if left_d >= right_d else -1))
                self.same_turn_streak = 1
                self.min_turn_until = now + 0.65
                self._transition('TURN', now)
            elif person_wait:
                sub_status = 'WAIT_PERSON'
            elif vehicle_wait:
                sub_status = 'WAIT_MOVING_VEHICLE'
            elif guidance is not None and pose is not None:
                if elapsed > 1.5:
                    self.consecutive_recovers = 0
                des_yaw = guidance[0]
                yaw_err = normalize_angle(des_yaw - pose[2])
                if abs(yaw_err) > 1.15:
                    self.target_turn_yaw = des_yaw
                    self.turn_dir = 1 if yaw_err > 0.0 else -1
                    self.min_turn_until = now + 0.12
                    self._transition('TURN', now)
                else:
                    steer_ang, path_clear = self._find_clear_steer_angle(valid, ed, yaw_err)
                    if emerg_d < self.emerg_stop_dist or path_clear < enter_d:
                        self.target_turn_yaw = None
                        self.turn_dir = (1 if steer_ang >= 0.0 else -1) if abs(steer_ang) > 0.08 else (1 if left_d >= right_d else -1)
                        self.min_turn_until = now + 0.22
                        self._transition('TURN', now)
                    else:
                        eff_c = min(path_clear, max(front_d, 0.70 * path_clear))
                        if eff_c >= slow_d:
                            base_lin = max_lin
                        else:
                            ratio = max(0.0, min(1.0, (eff_c - enter_d) / max(0.05, slow_d - enter_d)))
                            base_lin = min_lin + ratio * (max_lin - min_lin)
                        target_lin = max(min_lin, base_lin / (1.0 + 1.15 * abs(steer_ang)))
                        eff_l = min(left_d, smed('fl45', 0.0))
                        eff_r = min(right_d, smed('fr45', 0.0))
                        wall_push = 0.85 * (eff_l - eff_r) if (eff_l < 0.22 or eff_r < 0.22) else 0.0
                        target_ang = max(-2.4, min(2.4, 2.3 * steer_ang + wall_push))
                        if abs(steer_ang - yaw_err) > 0.18 and cls_name in ('person', 'vehicle', 'box'):
                            sub_status = f'AVOID_{cls_name.upper()}'
            elif front_d < enter_d or emerg_d < self.emerg_stop_dist:
                self.turn_dir = self._choose_turn_dir(left_d, right_d, pose, guidance, smed)
                self.min_turn_until = (now + 0.65) if self.target_turn_yaw is not None else 0.0
                self._transition('TURN', now)
            else:
                if elapsed > 2.0:
                    self.consecutive_recovers = 0
                ratio = max(0.0, min(1.0, (front_d - enter_d) / max(0.05, slow_d - enter_d)))
                target_lin = max_lin if front_d >= slow_d else (min_lin + ratio * (max_lin - min_lin))
                if left_d < self.side_repel_dist or right_d < self.side_repel_dist:
                    target_ang = max(-0.7, min(0.7, self.side_repel_gain * (left_d - right_d)))

        if self.state == 'TURN':
            elapsed = now - self.state_enter_time
            cur_yaw = pose[2] if pose is not None else self.current_odom_yaw
            if self.target_turn_yaw is not None and guidance is not None:
                self.target_turn_yaw = guidance[0]
            err_signed = normalize_angle(self.target_turn_yaw - cur_yaw) if self.target_turn_yaw is not None else 0.0
            aerr = abs(err_signed)
            if self.target_turn_yaw is not None and aerr < 2.6:
                self.turn_dir = 1 if err_signed > 0.0 else -1
            aligned = True if (self.target_turn_yaw is None or elapsed >= 2.8) else (aerr <= 0.28)
            can_exit = (aligned and front_d >= exit_d) or (self.target_turn_yaw is not None and aerr <= 0.28 and emerg_d >= self.emerg_stop_dist)
            if left_d < self.narrow_dist and right_d < self.narrow_dist and front_d < enter_d:
                self.consecutive_recovers += 1
                self.recover_turn_dir = self.turn_dir
                self.target_turn_yaw = None
                self._transition('RECOVER', now)
            elif elapsed > self.max_turn_dur:
                self.consecutive_recovers += 1
                self.recover_turn_dir = -self.turn_dir
                self.target_turn_yaw = None
                self._transition('RECOVER', now)
            elif now >= self.min_turn_until and can_exit and emerg_d >= self.emerg_stop_dist:
                self.target_turn_yaw = None
                self._transition('FORWARD', now)
                target_lin, target_ang = min_lin, 0.0
            else:
                target_lin = 0.0 if self.target_turn_yaw is not None else self.turn_lin
                scale = min(1.0, max(0.38, aerr / 0.85)) if self.target_turn_yaw is not None else 1.0
                target_ang = self.turn_dir * turn_ang * scale

        if self.state == 'RECOVER':
            elapsed = now - self.state_enter_time
            if self.consecutive_recovers > self.max_recovers:
                self.consecutive_recovers = 0
                self.recover_turn_dir = -self.recover_turn_dir
            if elapsed < self.rec_back_dur:
                if rear_d > self.rear_safe_dist:
                    target_lin, target_ang = -self.rec_back_spd, 0.0
                else:
                    target_lin, target_ang = 0.0, self.recover_turn_dir * self.rec_turn_spd
                sub_status = 'BACKUP'
            elif elapsed < self.rec_back_dur + self.rec_turn_dur:
                target_lin, target_ang = 0.0, self.recover_turn_dir * self.rec_turn_spd
                sub_status = 'SPIN'
            else:
                self.turn_dir = 1 if left_d >= right_d else -1
                self._transition('FORWARD', now)
                target_lin = target_ang = 0.0

        # Highest-priority LiDAR safety layer
        if emerg_d < self.emerg_stop_dist:
            if target_lin > 0.0:
                target_lin = 0.0
            if self.state != 'RECOVER':
                if emerg_d < self.emerg_stop_dist * 0.75 and rear_d > self.rear_safe_dist:
                    target_lin = -self.emerg_rev_spd
                if abs(target_ang) < 0.5:
                    target_ang = self.turn_dir * turn_ang
            sub_status = 'EMERGENCY_BRAKE'
        if target_lin < 0.0 and rear_d < self.rear_safe_dist:
            target_lin = 0.0

        # Smooth & clamp
        if target_lin <= 0.0 and (emerg_d < self.emerg_stop_dist or self.state == 'TURN'):
            cmd_lin = target_lin
        else:
            dv = self.max_lin_acc * dt
            cmd_lin = max(self.prev_cmd_lin - dv, min(self.prev_cmd_lin + dv, target_lin))
        dw = self.max_ang_acc * dt
        cmd_ang = max(self.prev_cmd_ang - dw, min(self.prev_cmd_ang + dw, target_ang))
        cmd_lin = max(-self.lin_clamp, min(self.lin_clamp, cmd_lin))
        cmd_ang = max(-self.ang_clamp, min(self.ang_clamp, cmd_ang))
        self.prev_cmd_lin, self.prev_cmd_ang = cmd_lin, cmd_ang

        twist = Twist()
        twist.linear.x, twist.angular.z = float(cmd_lin), float(cmd_ang)
        self.cmd_pub.publish(twist)
        extra = f':{sub_status}' if sub_status else ''
        self.state_pub.publish(String(data=f'{self.state}{extra} (class={cls_name}, F={front_d:.2f}m)'))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AvoidObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
