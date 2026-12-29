#!/usr/bin/env python3
"""Node A: Vectorized LiDAR Obstacle Avoidance & Smooth Goal Following."""

from collections import deque
import json
import math
import time
from typing import Dict, List, Optional, Tuple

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
from xe_tu_hanh.world_geometry import load_city_info, nearest_cell, normalize_angle, plan_cell_path, quat_to_yaw

VALID_LABELS = {'none', 'box', 'cylinder', 'person', 'vehicle'}
_CAND_RAD = np.radians(np.arange(-40, 44, 4, dtype=np.float32))
_PARAM_DEFAULTS = {
    'max_linear_speed': 1.65, 'min_linear_speed': 0.35, 'turn_angular_speed': 2.60,
    'max_linear_accel': 4.50, 'max_angular_accel': 10.00,
    'emergency_stop_dist': 0.20, 'rear_safe_dist': 0.18, 'both_sides_narrow_dist': 0.22,
    'side_repel_dist': 0.52, 'side_repel_gain': 1.05, 'max_turn_duration_sec': 5.0,
    'stuck_window_sec': 5.5, 'stuck_min_moved_m': 0.18,
    'recover_backup_speed': 0.18, 'recover_backup_duration_sec': 1.0,
    'recover_turn_speed': 1.25, 'recover_turn_duration_sec': 1.35,
    'scan_timeout': 0.50, 'watchdog_rate_hz': 15.0,
    'class_timeout_sec': 1.0, 'min_confidence': 0.60, 'goal_tolerance': 0.35,
}


class AvoidObstacleNode(Node):
    """3-state obstacle avoidance state machine with vectorized LiDAR & CNN modulation."""

    def __init__(self) -> None:
        super().__init__('avoid_obstacle')
        for k, v in _PARAM_DEFAULTS.items():
            self.declare_parameter(k, v)
        p = {k: float(self.get_parameter(k).value) for k in _PARAM_DEFAULTS}

        self.r_min, self.r_max = 0.05, 12.0
        self.max_lin_base, self.min_lin_base = p['max_linear_speed'], p['min_linear_speed']
        self.turn_ang_base = p['turn_angular_speed']
        self.max_lin_acc, self.max_ang_acc = p['max_linear_accel'], p['max_angular_accel']
        self.emerg_stop_dist, self.rear_safe_dist = p['emergency_stop_dist'], p['rear_safe_dist']
        self.narrow_dist = p['both_sides_narrow_dist']
        self.side_repel_dist, self.side_repel_gain = p['side_repel_dist'], p['side_repel_gain']
        self.max_turn_dur = p['max_turn_duration_sec']
        self.stuck_window, self.stuck_min_moved = p['stuck_window_sec'], p['stuck_min_moved_m']
        self.rec_back_spd, self.rec_back_dur = p['recover_backup_speed'], p['recover_backup_duration_sec']
        self.rec_turn_spd, self.rec_turn_dur = p['recover_turn_speed'], p['recover_turn_duration_sec']
        self.scan_timeout = p['scan_timeout']
        self.class_timeout, self.min_conf = p['class_timeout_sec'], p['min_confidence']
        self.goal_tol_sq = p['goal_tolerance'] ** 2

        self.state = 'FORWARD'
        self.state_enter_time: Optional[float] = None
        self.turn_dir = self.recover_turn_dir = 1
        self.min_turn_until = 0.0
        self.target_turn_yaw: Optional[float] = None
        self.speed_scale = 1.0

        self.prev_cmd_lin = self.prev_cmd_ang = 0.0
        self.prev_scan_time: Optional[float] = None
        self.last_scan_sim: Optional[float] = None
        self.last_scan_wall: Optional[float] = None

        self.odom_history: deque = deque(maxlen=220)
        self.current_odom_xy: Optional[Tuple[float, float]] = None
        self.current_odom_yaw = 0.0

        self.graph_loaded = False
        self.cells_xy: Dict[str, Tuple[float, float]] = {}
        self.adj: Dict[str, List[str]] = {}
        self.start_pose = (0.0, 0.0, 0.0)
        self._start_cos, self._start_sin = 1.0, 0.0
        self.goal_world_xy: Optional[Tuple[float, float]] = None
        self.goal_cell: Optional[str] = None
        self.cached_leg_keys: List[str] = []
        self.goal_reached, self.paused = True, False
        self.gz_world_pose: Optional[Tuple[float, float, float]] = None
        self.pose_hold_until = self.goal_check_after = 0.0

        self._scan_sig: Optional[Tuple[int, float, float]] = None
        self._angles: Optional[np.ndarray] = None
        self._edge_off: Optional[np.ndarray] = None
        self._masks: Dict[str, np.ndarray] = {}

        self.raw_label, self.raw_conf = 'none', 1.0
        self.last_class_time: Optional[float] = None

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

        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(1.0 / max(5.0, p['watchdog_rate_hz']), self._watchdog_cb, clock=self.steady_clock)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _ensure_graph(self) -> None:
        if self.graph_loaded:
            return
        self.graph_loaded = True
        try:
            info = load_city_info()
            sp = info.get('start_pose') or info.get('start') or {}
            sx, sy, syaw = float(sp.get('x', 0.0)), float(sp.get('y', 0.0)), float(sp.get('yaw', 0.0))
            self.start_pose = (sx, sy, syaw)
            self._start_cos, self._start_sin = math.cos(syaw), math.sin(syaw)
            self.cells_xy = {f"{c['r']},{c['c']}": (float(c['x']), float(c['y'])) for c in info.get('cells', [])}
            self.adj = {k: list(v) for k, v in info.get('adjacency', {}).items()}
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
        if self.current_odom_xy is None:
            return None
        return self._odom_to_world(self.current_odom_xy[0], self.current_odom_xy[1], self.current_odom_yaw)

    def _init_scan_cache(self, n: int, ang_min: float, ang_inc: float) -> None:
        self._scan_sig = (n, ang_min, ang_inc)
        ang = ang_min + np.arange(n, dtype=np.float32) * ang_inc
        ca, sa = np.cos(ang), np.abs(np.sin(ang))
        lx = np.where(ca >= 0.0, 0.16, 0.15)
        self._angles = ang
        self._edge_off = np.minimum(lx / np.maximum(np.abs(ca), 1e-3), 0.12 / np.maximum(sa, 1e-3)).astype(np.float32)
        abs_a = np.abs(ang)
        self._masks = {
            'front': abs_a <= math.radians(16.0),
            'left': (ang > math.radians(16.0)) & (ang <= math.radians(100.0)),
            'right': (ang >= -math.radians(100.0)) & (ang < -math.radians(16.0)),
            'rear': abs_a >= math.radians(145.0),
            'emerg': abs_a <= math.radians(60.0),
            'fl45': (ang >= math.radians(24.0)) & (ang <= math.radians(52.0)),
            'fr45': (ang >= math.radians(-52.0)) & (ang <= math.radians(-24.0)),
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
        smin = lambda name: float(vals.min()) if (vals := ed[self._masks[name] & valid]).size else self.r_max
        smed = lambda name, d=self.r_max: float(np.median(vals)) if (vals := ed[self._masks[name] & valid]).size else d
        return smin('front'), smed('left'), smed('right'), smin('rear'), smin('emerg'), valid, ed, smed

    def _find_clear_steer_angle(self, valid: np.ndarray, ed: np.ndarray, goal_rel_yaw: float,
                                lat_margin: float) -> Tuple[float, float]:
        sel = self._masks['steer'] & valid & (ed < 2.6)
        r_e, a = ed[sel], self._angles[sel]
        goal_clamp = max(-0.75, min(0.75, goal_rel_yaw))
        if r_e.size == 0:
            return goal_rel_yaw, 2.2

        da = a - goal_clamp
        m = np.abs(da) < 1.15
        if np.any(m):
            re_m, da_m = r_e[m], da[m]
            fwd = re_m * np.cos(da_m)
            hit = (fwd > 0.0) & ((re_m + 0.12) * np.abs(np.sin(da_m)) < lat_margin)
            c_goal = float(min(2.2, float(fwd[hit].min()))) if np.any(hit) else 2.2
        else:
            c_goal = 2.2
        if c_goal >= 1.10:
            return goal_rel_yaw, c_goal

        da_mat = a[:, None] - _CAND_RAD[None, :]
        re_col = r_e[:, None]
        fwd_mat = re_col * np.cos(da_mat)
        hit_mat = (np.abs(da_mat) < 1.15) & (fwd_mat > 0.0) & ((re_col + 0.12) * np.abs(np.sin(da_mat)) < lat_margin)
        cl = np.where(hit_mat, fwd_mat, 2.2).min(axis=0)
        scores = (1.8 * np.abs(_CAND_RAD - goal_clamp) + 0.35 * np.abs(_CAND_RAD)
                  - 0.15 * np.minimum(cl, 1.35) + 3.5 * np.maximum(0.0, 0.85 - cl))
        scores = np.where((cl < 0.50) & (cl < c_goal), 1e9, scores)
        best_i = int(np.argmin(scores))
        return (goal_clamp, c_goal) if scores[best_i] >= 1e8 else (float(_CAND_RAD[best_i]), float(cl[best_i]))

    def _watchdog_cb(self) -> None:
        if self.last_scan_wall is None:
            return
        wall_el = time.monotonic() - self.last_scan_wall
        now_sim = self._now_sec()
        sim_el = (now_sim - self.last_scan_sim) if (self.last_scan_sim and now_sim > self.last_scan_sim) else 0.0
        el = max(wall_el, sim_el)
        if el > self.scan_timeout:
            self.prev_cmd_lin = self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data=f'SCAN_LOST_STOP ({el:.2f}s)'))

    def on_dynamic_pose(self, msg: TFMessage) -> None:
        if msg.transforms and time.monotonic() >= self.pose_hold_until:
            tr = msg.transforms[0].transform
            q = tr.rotation
            self.gz_world_pose = (float(tr.translation.x), float(tr.translation.y),
                                  quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w)))

    def on_odom(self, msg: Odometry) -> None:
        t = self._now_sec() or (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        q = msg.pose.pose.orientation
        self.current_odom_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self.current_odom_yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        wpose = self._get_world_pose()
        wx, wy, wyaw = wpose if wpose is not None else (*self.current_odom_xy, self.current_odom_yaw)
        self.odom_history.append((t, wx, wy, wyaw))

        if not self.goal_reached and self.goal_world_xy is not None and time.monotonic() >= self.goal_check_after:
            dx, dy = wx - self.goal_world_xy[0], wy - self.goal_world_xy[1]
            if dx * dx + dy * dy <= self.goal_tol_sq:
                self.goal_reached = True
                self.goal_reached_pub.publish(Bool(data=True))

    def on_obstacle_class(self, msg: String) -> None:
        if ':' not in msg.data:
            return
        label, conf_s = msg.data.strip().split(':', 1)
        label = label.strip().lower()
        if label in VALID_LABELS:
            try:
                self.raw_label, self.raw_conf = label, float(conf_s)
                self.last_class_time = self._now_sec()
            except ValueError:
                pass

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
        new_xy = (gx, gy) if (msg.header.frame_id or 'world').strip() == 'world' else self._odom_to_world(gx, gy, 0.0)[:2]
        changed = (self.goal_world_xy is None
                   or (new_xy[0] - self.goal_world_xy[0]) ** 2 + (new_xy[1] - self.goal_world_xy[1]) ** 2 > 0.0025)
        self.goal_world_xy = new_xy
        self.goal_cell = nearest_cell(self.cells_xy, new_xy[0], new_xy[1]) if self.cells_xy else None
        if changed or self.goal_reached:
            self._reset_leg(force_forward=True)

    def on_planned_path(self, msg: Path) -> None:
        self._ensure_graph()
        is_world = (msg.header.frame_id or 'world').strip() == 'world'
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
                self.gz_world_pose = (float(payload.get('x', self.start_pose[0])),
                                      float(payload.get('y', self.start_pose[1])),
                                      float(payload.get('yaw', self.start_pose[2])))
                self.pose_hold_until = time.monotonic() + 0.35
            self._reset_leg(force_forward=is_tp)

    def _route_guidance(self, pose: Tuple[float, float, float]) -> Optional[float]:
        if not self.cells_xy or self.goal_world_xy is None:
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
                    if nb != route[1]:
                        bx, by = self.cells_xy[nb]
                        if abs((cx - bx) * ux + (cy - by) * uy) < 0.20 and (wx - cx) * (bx - cx) + (wy - cy) * (by - cy) > 0.20 * d01:
                            return math.atan2(cy - wy, cx - wx)
            s_ahead = max(0.0, along) + 1.05
            if s_ahead <= d01 or len(route) < 3:
                s_c = min(d01, s_ahead)
                tx, ty = cx + ux * s_c, cy + uy * s_c
            else:
                n2x, n2y = self.cells_xy[route[2]]
                tx, ty = (cx + ux * s_ahead, cy + uy * s_ahead) if (n2x - nx) * ux + (n2y - ny) * uy > 0.50 * d01 else (nx, ny)
            return math.atan2(ty - wy, tx - wx)
        return math.atan2(gy - wy, gx - wx) if route is not None else None

    def _resolve_class(self, now: float) -> str:
        if self.last_class_time is None or (now - self.last_class_time) > self.class_timeout or self.raw_conf < self.min_conf:
            return 'none'
        return self.raw_label

    def _is_stuck(self, now: float) -> bool:
        if not self.odom_history:
            return False
        ox = oy = None
        for t, x, y, _ in self.odom_history:
            if (now - t) >= self.stuck_window:
                ox, oy = x, y
            else:
                break
        if ox is None:
            return False
        return math.hypot(self.odom_history[-1][1] - ox, self.odom_history[-1][2] - oy) < self.stuck_min_moved

    def _transition(self, new_state: str, now: float) -> None:
        if new_state != self.state:
            self.state = new_state
            self.state_enter_time = now
            if new_state == 'RECOVER':
                self.odom_history.clear()

    def on_scan(self, msg: LaserScan) -> None:
        now = self._now_sec() or (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        self.last_scan_sim, self.last_scan_wall = now, time.monotonic()

        if self.paused or self.goal_reached:
            self.prev_cmd_lin = self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data='PAUSED' if self.paused else 'GOAL_REACHED'))
            return

        if self.state_enter_time is None:
            self.state_enter_time = now
        dt = min(0.5, now - self.prev_scan_time) if (self.prev_scan_time and now - self.prev_scan_time > 1e-4) else 0.1
        self.prev_scan_time = now

        front_d, left_d, right_d, rear_d, emerg_d, valid, ed, smed = self._preprocess_scan(msg)
        cls_name = self._resolve_class(now)
        slow_d = 1.35 if cls_name == 'person' else (1.25 if cls_name == 'vehicle' else 0.95)
        enter_d, exit_d = (0.30, 0.52) if cls_name in ('person', 'vehicle') else (0.26, 0.48)
        lat_margin = 0.22 if cls_name in ('person', 'vehicle') else 0.19

        max_lin = self.max_lin_base * self.speed_scale
        min_lin = self.min_lin_base * min(1.3, self.speed_scale)
        turn_ang = self.turn_ang_base * min(1.4, self.speed_scale)

        target_lin = target_ang = 0.0
        sub_status = ''
        pose = self._get_world_pose()
        des_yaw = self._route_guidance(pose) if pose is not None else None

        if self.state == 'FORWARD':
            if (left_d < self.narrow_dist and right_d < self.narrow_dist and front_d < enter_d) or self._is_stuck(now):
                self.recover_turn_dir = 1 if left_d >= right_d else -1
                self._transition('RECOVER', now)
            elif des_yaw is not None and pose is not None:
                yaw_err = normalize_angle(des_yaw - pose[2])
                if abs(yaw_err) > 1.85:
                    self.target_turn_yaw = des_yaw
                    self.turn_dir = 1 if yaw_err > 0.0 else -1
                    self.min_turn_until = now + 0.12
                    self._transition('TURN', now)
                else:
                    steer_ang, path_clear = self._find_clear_steer_angle(valid, ed, yaw_err, lat_margin)
                    if emerg_d < self.emerg_stop_dist or path_clear < enter_d:
                        self.target_turn_yaw = None
                        self.turn_dir = (1 if steer_ang >= 0.0 else -1) if abs(steer_ang) > 0.08 else (1 if left_d >= right_d else -1)
                        self.min_turn_until = now + 0.20
                        self._transition('TURN', now)
                    else:
                        eff_c = min(path_clear, max(front_d, 0.70 * path_clear))
                        ratio = max(0.0, min(1.0, (eff_c - enter_d) / max(0.05, slow_d - enter_d)))
                        base_lin = max_lin if eff_c >= slow_d else (min_lin + ratio * (max_lin - min_lin))
                        target_lin = max(min_lin, base_lin / (1.0 + 1.30 * abs(steer_ang)))
                        eff_l, eff_r = min(left_d, smed('fl45', 0.0)), min(right_d, smed('fr45', 0.0))
                        wall_push = 0.85 * (eff_l - eff_r) if (eff_l < 0.22 or eff_r < 0.22) else 0.0
                        target_ang = max(-2.6, min(2.6, 2.35 * steer_ang + wall_push))
                        if cls_name in ('person', 'vehicle') and (abs(steer_ang - yaw_err) > 0.15 or eff_c < slow_d):
                            sub_status = f'AVOID_{cls_name.upper()}'
            elif front_d < enter_d or emerg_d < self.emerg_stop_dist:
                self.turn_dir = 1 if left_d >= right_d else -1
                self.min_turn_until = 0.0
                self._transition('TURN', now)
            else:
                ratio = max(0.0, min(1.0, (front_d - enter_d) / max(0.05, slow_d - enter_d)))
                target_lin = max_lin if front_d >= slow_d else (min_lin + ratio * (max_lin - min_lin))
                if left_d < self.side_repel_dist or right_d < self.side_repel_dist:
                    target_ang = max(-0.7, min(0.7, self.side_repel_gain * (left_d - right_d)))

        if self.state == 'TURN':
            elapsed = now - self.state_enter_time
            cur_yaw = pose[2] if pose is not None else self.current_odom_yaw
            if self.target_turn_yaw is not None and des_yaw is not None:
                self.target_turn_yaw = des_yaw
            err_signed = normalize_angle(self.target_turn_yaw - cur_yaw) if self.target_turn_yaw is not None else 0.0
            aerr = abs(err_signed)
            if self.target_turn_yaw is not None and aerr < 2.6:
                self.turn_dir = 1 if err_signed > 0.0 else -1
            aligned = (self.target_turn_yaw is None) or (elapsed >= 2.8) or (aerr <= 0.30)
            can_exit = (aligned and front_d >= exit_d) or (self.target_turn_yaw is not None and aerr <= 0.30 and emerg_d >= self.emerg_stop_dist)
            if (left_d < self.narrow_dist and right_d < self.narrow_dist and front_d < enter_d) or elapsed > self.max_turn_dur:
                self.recover_turn_dir = self.turn_dir if front_d < enter_d else -self.turn_dir
                self.target_turn_yaw = None
                self._transition('RECOVER', now)
            elif now >= self.min_turn_until and can_exit and emerg_d >= self.emerg_stop_dist:
                self.target_turn_yaw = None
                self._transition('FORWARD', now)
                target_lin = min_lin
            else:
                target_lin = 0.0
                scale = min(1.0, max(0.38, aerr / 0.85)) if self.target_turn_yaw is not None else 1.0
                target_ang = self.turn_dir * turn_ang * scale

        if self.state == 'RECOVER':
            elapsed = now - self.state_enter_time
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

        if emerg_d < self.emerg_stop_dist:
            target_lin = min(0.0, target_lin)
            if self.state != 'RECOVER':
                if emerg_d < self.emerg_stop_dist * 0.75 and rear_d > self.rear_safe_dist:
                    target_lin = -0.14
                if abs(target_ang) < 0.5:
                    target_ang = self.turn_dir * turn_ang
            sub_status = 'EMERGENCY_BRAKE'
        if target_lin < 0.0 and rear_d < self.rear_safe_dist:
            target_lin = 0.0

        cmd_lin = target_lin if (target_lin <= 0.0 and (emerg_d < self.emerg_stop_dist or self.state == 'TURN')) else max(
            self.prev_cmd_lin - self.max_lin_acc * dt, min(self.prev_cmd_lin + self.max_lin_acc * dt, target_lin))
        dw = self.max_ang_acc * dt
        cmd_ang = max(self.prev_cmd_ang - dw, min(self.prev_cmd_ang + dw, target_ang))
        cmd_lin, cmd_ang = max(-2.2, min(2.2, cmd_lin)), max(-4.5, min(4.5, cmd_ang))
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
