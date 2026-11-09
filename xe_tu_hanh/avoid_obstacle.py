#!/usr/bin/env python3
"""
Node A: Obstacle Avoidance State Machine (FORWARD, TURN, RECOVER) for xe_tu_hanh.

Subscribes:
  - /scan (sensor_msgs/msg/LaserScan): 2D LiDAR 360 deg at 10 Hz.
  - /odom (nav_msgs/msg/Odometry): Robot odometry for stuck detection.
  - /obstacle_class (std_msgs/msg/String): CNN obstacle classification in unified format:
        "label:confidence"  (e.g., "person:0.93", "box:0.85", "none:1.0")
        Valid labels: {none, box, cylinder, person, vehicle}
        - confidence < min_confidence (0.6) -> treated as generic static obstacle ("box").
        - No message within class_timeout_sec (1.0 s) -> treated as "none".

Publishes:
  - /cmd_vel (geometry_msgs/msg/Twist): Velocity command at scan rate (10 Hz) + watchdog stop.
  - /avoid_state (std_msgs/msg/String): Current state string for RViz/terminal monitoring.

Architectural Limitations (CNN + LiDAR coupling):
  - Whole-image classification without object localization: Node B (ObstacleCNN) classifies
    the entire camera image without bounding-box or depth localization.
  - Nearest-obstacle association assumption: Node A assumes the closest obstacle detected
    in the front LiDAR sector ([-32 deg, +32 deg]) is the same object seen by the CNN in
    the front camera's 60-deg FOV. When two objects are side-by-side or at different depths
    within the front FOV (e.g., a low box closer than a person), Node A applies the CNN
    class thresholds to the nearest LiDAR distance.
"""

from collections import deque
import json
import math
import os
import statistics
import time
from typing import Dict, List, Optional, Set, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage
import tf2_ros
from xe_tu_hanh.world_geometry import (
    nearest_cell, normalize_angle, path_length, plan_cell_path, polyline_length, quat_to_yaw,
)


VALID_LABELS = {'none', 'box', 'cylinder', 'person', 'vehicle'}


class AvoidObstacleNode(Node):
    """3-state obstacle avoidance state machine with CNN class modulation, LiDAR safety layer, and scan watchdog."""

    def __init__(self) -> None:
        super().__init__('avoid_obstacle')

        # 1. Declare all parameters (loaded from config/avoid_params.yaml, no hard-coding)
        self.declare_parameter('lidar_offset_x', 0.0)
        self.declare_parameter('front_edge_offset', 0.16)
        self.declare_parameter('side_edge_offset', 0.12)
        self.declare_parameter('rear_edge_offset', 0.15)

        self.declare_parameter('scan_range_min', 0.05)
        self.declare_parameter('scan_range_max', 12.0)
        self.declare_parameter('front_angle_deg', 32.0)
        self.declare_parameter('side_angle_min_deg', 32.0)
        self.declare_parameter('side_angle_max_deg', 100.0)
        self.declare_parameter('rear_angle_deg', 145.0)
        self.declare_parameter('emergency_angle_deg', 68.0)

        self.declare_parameter('max_linear_speed', 0.38)
        self.declare_parameter('min_linear_speed', 0.10)
        self.declare_parameter('turn_angular_speed', 1.15)
        self.declare_parameter('turn_linear_speed', 0.0)
        self.declare_parameter('max_linear_accel', 0.90)
        self.declare_parameter('max_angular_accel', 4.00)

        self.declare_parameter('emergency_stop_dist', 0.18)
        self.declare_parameter('rear_safe_dist', 0.20)
        self.declare_parameter('both_sides_narrow_dist', 0.28)
        self.declare_parameter('side_repel_dist', 0.40)
        self.declare_parameter('side_repel_gain', 0.75)
        self.declare_parameter('both_sides_open_dist', 0.80)
        self.declare_parameter('same_turn_streak_limit', 3)

        self.declare_parameter('max_turn_duration_sec', 5.5)
        self.declare_parameter('stuck_window_sec', 6.0)
        self.declare_parameter('stuck_min_moved_m', 0.18)
        self.declare_parameter('recover_backup_speed', 0.18)
        self.declare_parameter('recover_backup_duration_sec', 1.2)
        self.declare_parameter('recover_turn_speed', 1.20)
        self.declare_parameter('recover_turn_duration_sec', 1.4)
        self.declare_parameter('max_consecutive_recovers', 5)

        self.declare_parameter('scan_timeout', 0.50)
        self.declare_parameter('watchdog_rate_hz', 20.0)

        self.declare_parameter('class_timeout_sec', 1.0)
        self.declare_parameter('min_confidence', 0.60)

        self.declare_parameter('none_slowdown_dist', 1.00)
        self.declare_parameter('none_turn_enter_dist', 0.45)
        self.declare_parameter('none_turn_exit_dist', 0.82)

        self.declare_parameter('box_slowdown_dist', 1.00)
        self.declare_parameter('box_turn_enter_dist', 0.48)
        self.declare_parameter('box_turn_exit_dist', 0.85)

        self.declare_parameter('cylinder_slowdown_dist', 1.00)
        self.declare_parameter('cylinder_turn_enter_dist', 0.48)
        self.declare_parameter('cylinder_turn_exit_dist', 0.85)

        self.declare_parameter('person_slowdown_dist', 2.00)
        self.declare_parameter('person_turn_enter_dist', 0.85)
        self.declare_parameter('person_turn_exit_dist', 1.15)
        self.declare_parameter('person_stop_dist', 0.55)

        self.declare_parameter('vehicle_slowdown_dist', 1.50)
        self.declare_parameter('vehicle_turn_enter_dist', 0.70)
        self.declare_parameter('vehicle_turn_exit_dist', 0.95)
        self.declare_parameter('vehicle_motion_speed_thresh', 0.15)
        self.declare_parameter('maze_explore_mode', False)
        self.declare_parameter('maze_cell_pitch', 1.40)

        # Anti-looping / anti-circling & physical clamp parameters
        self.declare_parameter('min_alt_turn_clearance', 0.50)
        self.declare_parameter('loop_window_sec', 14.0)
        self.declare_parameter('loop_min_travel_m', 2.20)
        self.declare_parameter('loop_max_net_disp_m', 0.55)
        self.declare_parameter('emerg_reverse_speed', 0.10)
        self.declare_parameter('max_linear_clamp', 0.40)
        self.declare_parameter('max_angular_clamp', 1.50)

        # State machine variables
        self.state: str = 'FORWARD'
        self.state_enter_time: Optional[float] = None
        self.turn_dir: int = 1  # +1 for left (CCW), -1 for right (CW)
        self.same_turn_streak: int = 0
        self.consecutive_recovers: int = 0
        self.recover_turn_dir: int = 1
        self.min_turn_until_time: float = 0.0

        # Velocity smoothing state
        self.prev_cmd_lin: float = 0.0
        self.prev_cmd_ang: float = 0.0
        self.prev_scan_time: Optional[float] = None
        self.prev_front_dist: Optional[float] = None

        # Scan loss watchdog state
        self.last_scan_sim_time: Optional[float] = None
        self.last_scan_wall_time: Optional[float] = None
        self.scan_lost_active: bool = False

        # Odom progression history: deque of (sim_time_sec, wx, wy, wyaw)
        self.odom_history: deque = deque(maxlen=250)
        self.current_odom_xy: Optional[Tuple[float, float]] = None
        self.current_odom_yaw: float = 0.0
        self.current_coarse_cell: Optional[Tuple[int, int]] = None
        self.coarse_visit_counts: dict = {}
        self.last_branch_turn_time: float = -10.0
        self.last_loop_escape_time: float = -20.0
        self.maze_graph_loaded: bool = False
        self.maze_cells_xy: Dict[str, Tuple[float, float]] = {}
        self.maze_adj: Dict[str, List[str]] = {}
        self.maze_start_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.goal_world_xy: Optional[Tuple[float, float]] = None
        self.maze_visited_rc: Set[str] = set()
        self.target_turn_yaw: Optional[float] = None

        # Go-to-goal (shortest route) mode: follow the BFS route to /goal, stop when arrived
        self.declare_parameter('follow_path', True)
        self.declare_parameter('goal_tolerance', 0.30)
        self.goal_reached: bool = False
        self.paused: bool = False
        self.travel_m: float = 0.0
        self.last_travel_xy: Optional[Tuple[float, float]] = None
        self.optimal_len_m: Optional[float] = None
        self.planned_world_pts: List[Tuple[float, float]] = []
        self.gz_world_pose: Optional[Tuple[float, float, float]] = None
        self.pose_hold_until_wall: float = 0.0
        self.goal_check_after_wall: float = 0.0
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        # CNN obstacle class state
        self.raw_class_label: str = 'none'
        self.raw_class_conf: float = 1.0
        self.last_class_msg_time: Optional[float] = None
        self.active_class: str = 'none'

        # Publishers & Subscribers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/avoid_state', 10)
        self.goal_reached_pub = self.create_publisher(
            Bool, '/goal_reached',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                       reliability=ReliabilityPolicy.RELIABLE),
        )

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.dyn_pose_sub = self.create_subscription(
            TFMessage, '/world/dynamic_pose', self.on_dynamic_pose, 10
        )
        self.class_sub = self.create_subscription(String, '/obstacle_class', self.on_obstacle_class, 10)
        self.goal_sub = self.create_subscription(PoseStamped, '/goal', self.on_goal, latched_qos)
        self.path_sub = self.create_subscription(Path, '/planned_path', self.on_planned_path, latched_qos)
        self.ctrl_sub = self.create_subscription(String, '/control_cmd', self.on_control_cmd, 10)

        watchdog_rate = max(5.0, float(self.get_parameter('watchdog_rate_hz').value))
        self.steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.watchdog_timer = self.create_timer(
            1.0 / watchdog_rate, self._watchdog_timer_cb, clock=self.steady_clock
        )

        self.get_logger().info(
            'AvoidObstacleNode started in state [FORWARD]. Waiting for /scan messages...'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _watchdog_timer_cb(self) -> None:
        if self.last_scan_wall_time is None:
            return
        scan_timeout = float(self.get_parameter('scan_timeout').value)
        wall_elapsed = time.monotonic() - self.last_scan_wall_time
        now_sim = self._now_sec()
        sim_elapsed = (
            (now_sim - self.last_scan_sim_time)
            if (self.last_scan_sim_time is not None and now_sim > self.last_scan_sim_time)
            else 0.0
        )
        elapsed = max(wall_elapsed, sim_elapsed)

        if elapsed > scan_timeout:
            if not self.scan_lost_active:
                self.scan_lost_active = True
                self.get_logger().warning(
                    f'[WATCHDOG] No /scan received for {elapsed:.2f}s (> scan_timeout={scan_timeout:.2f}s). '
                    f'Entering SCAN_LOST stop mode (publishing cmd_vel = 0, 0).'
                )
            self.prev_cmd_lin = 0.0
            self.prev_cmd_ang = 0.0
            stop_twist = Twist()
            self.cmd_pub.publish(stop_twist)
            state_msg = String()
            state_msg.data = f'SCAN_LOST_STOP (elapsed={elapsed:.2f}s)'
            self.state_pub.publish(state_msg)

    @staticmethod
    def _norm_ang(a: float) -> float:
        return normalize_angle(a)

    def _ensure_maze_graph(self) -> None:
        if self.maze_graph_loaded:
            return
        self.maze_graph_loaded = True
        try:
            pkg_share = get_package_share_directory('xe_tu_hanh')
            info_path = os.path.join(pkg_share, 'maps', 'current_scenario_info.json')
            if os.path.isfile(info_path):
                with open(info_path, 'r', encoding='utf-8') as f:
                    info = json.load(f)
                sp = info.get('start_pose') or info.get('start') or {}
                self.maze_start_pose = (
                    float(sp.get('x', 0.0)),
                    float(sp.get('y', 0.0)),
                    float(sp.get('yaw', 0.0)),
                )
                gp = info.get('goal_pose') or info.get('goal')
                if isinstance(gp, dict) and 'x' in gp and 'y' in gp:
                    self.goal_world_xy = (float(gp['x']), float(gp['y']))
                if info.get('layout') == 'maze' and 'cells' in info and 'adjacency' in info:
                    for cell in info['cells']:
                        k = f"{cell['r']},{cell['c']}"
                        self.maze_cells_xy[k] = (float(cell['x']), float(cell['y']))
                    self.maze_adj = {k: list(v) for k, v in info['adjacency'].items()}
        except Exception:
            pass

    def on_dynamic_pose(self, msg: TFMessage) -> None:
        if not msg.transforms or time.monotonic() < self.pose_hold_until_wall:
            return
        tr = msg.transforms[0].transform
        wx = float(tr.translation.x)
        wy = float(tr.translation.y)
        q = tr.rotation
        wyaw = quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w))
        self.gz_world_pose = (wx, wy, wyaw)

    def _reset_leg_tracking(self, reason: str, force_forward: bool = False) -> None:
        was_reached = self.goal_reached
        self.goal_reached = False
        self.paused = False
        self.travel_m = 0.0
        self.last_travel_xy = None
        self.optimal_len_m = None
        self.target_turn_yaw = None
        self.odom_history.clear()
        self.goal_check_after_wall = time.monotonic() + 0.50
        if was_reached:
            self.goal_reached_pub.publish(Bool(data=False))
        if (force_forward or was_reached) and self.state != 'FORWARD':
            self._transition_to('FORWARD', self._now_sec(), reason)

    def on_goal(self, msg: PoseStamped) -> None:
        self._ensure_maze_graph()
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        frame = (msg.header.frame_id or 'map').strip()
        if frame == 'world':
            new_xy = (gx, gy)
        else:
            wx, wy, _ = self._odom_to_world(gx, gy, 0.0)
            new_xy = (wx, wy)
        changed = (
            self.goal_world_xy is None
            or math.hypot(new_xy[0] - self.goal_world_xy[0], new_xy[1] - self.goal_world_xy[1]) > 0.05
        )
        self.goal_world_xy = new_xy
        if changed or self.goal_reached:
            self._reset_leg_tracking(f'new goal ({new_xy[0]:.2f}, {new_xy[1]:.2f})', force_forward=False)

    def on_planned_path(self, msg: Path) -> None:
        self._ensure_maze_graph()
        frame = (msg.header.frame_id or 'map').strip()
        pts: List[Tuple[float, float]] = []
        for ps in msg.poses:
            px = float(ps.pose.position.x)
            py = float(ps.pose.position.y)
            if frame == 'world':
                pts.append((px, py))
            else:
                wx, wy, _ = self._odom_to_world(px, py, 0.0)
                pts.append((wx, wy))
        self.planned_world_pts = pts
        if len(pts) >= 2 and self.optimal_len_m is None and not self.maze_cells_xy:
            self.optimal_len_m = polyline_length(pts)

    def on_control_cmd(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            payload = {'action': msg.data.strip()}
        action = str(payload.get('action', '')).lower()
        if action == 'pause':
            self.paused = True
            self.get_logger().info('[CONTROL] Robot paused by user.')
        elif action == 'resume':
            self.paused = False
            self.get_logger().info('[CONTROL] Robot resumed by user.')
        elif action == 'toggle_pause':
            self.paused = not self.paused
            self.get_logger().info(f'[CONTROL] Robot paused={self.paused}')
        elif action in ('replan', 'reset', 'set_start'):
            is_teleport = action in ('reset', 'set_start')
            if is_teleport:
                self._ensure_maze_graph()
                self.maze_visited_rc.clear()
                self.coarse_visit_counts.clear()
                sx = float(payload.get('x', self.maze_start_pose[0]))
                sy = float(payload.get('y', self.maze_start_pose[1]))
                syaw = float(payload.get('yaw', self.maze_start_pose[2]))
                self.gz_world_pose = (sx, sy, syaw)
                self.pose_hold_until_wall = time.monotonic() + 0.35
            self._reset_leg_tracking(f'control_cmd={action}', force_forward=is_teleport)
            if is_teleport and self.gz_world_pose is not None:
                self.last_travel_xy = (self.gz_world_pose[0], self.gz_world_pose[1])
            if self.planned_world_pts and not self.maze_cells_xy:
                self.optimal_len_m = polyline_length(self.planned_world_pts)
            elif self.maze_cells_xy and self.goal_world_xy is not None:
                pose = self._get_world_pose()
                if pose is not None:
                    sk = nearest_cell(self.maze_cells_xy, pose[0], pose[1])
                    gk = nearest_cell(self.maze_cells_xy, self.goal_world_xy[0], self.goal_world_xy[1])
                    full = plan_cell_path(self.maze_adj, sk, gk)
                    if full is not None:
                        self.optimal_len_m = path_length(self.maze_cells_xy, full)

    def _room_path_guidance(self) -> Optional[float]:
        """Lookahead heading (world yaw) along planned_world_pts or toward goal_world_xy in room mode."""
        if not bool(self.get_parameter('follow_path').value) or self.goal_world_xy is None:
            return None
        pose = self._get_world_pose()
        if pose is None:
            return None
        wx, wy, _ = pose
        pts = self.planned_world_pts
        if len(pts) >= 2:
            closest_idx = min(range(len(pts)), key=lambda i: math.hypot(wx - pts[i][0], wy - pts[i][1]))
            target = pts[-1]
            for j in range(closest_idx, len(pts)):
                if math.hypot(pts[j][0] - wx, pts[j][1] - wy) >= 0.45:
                    target = pts[j]
                    break
            return math.atan2(target[1] - wy, target[0] - wx)
        gx, gy = self.goal_world_xy
        return math.atan2(gy - wy, gx - wx)

    def _odom_to_world(self, ox: float, oy: float, oyaw: float) -> Tuple[float, float, float]:
        sx, sy, syaw = self.maze_start_pose
        c = math.cos(syaw)
        s = math.sin(syaw)
        wx = sx + ox * c - oy * s
        wy = sy + ox * s + oy * c
        wyaw = self._norm_ang(syaw + oyaw)
        return wx, wy, wyaw

    def _get_world_pose(self) -> Optional[Tuple[float, float, float]]:
        self._ensure_maze_graph()
        if self.gz_world_pose is not None:
            return self.gz_world_pose
        try:
            if self.tf_buffer.can_transform('world', 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform('world', 'base_link', rclpy.time.Time())
                wx = float(t.transform.translation.x)
                wy = float(t.transform.translation.y)
                q = t.transform.rotation
                wyaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                return wx, wy, wyaw
            if self.tf_buffer.can_transform('map', 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
                mx = float(t.transform.translation.x)
                my = float(t.transform.translation.y)
                q = t.transform.rotation
                myaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                return self._odom_to_world(mx, my, myaw)
        except Exception:
            pass
        if self.current_odom_xy is None:
            return None
        return self._odom_to_world(self.current_odom_xy[0], self.current_odom_xy[1], self.current_odom_yaw)

    def _next_unvisited_guidance(self) -> Optional[Tuple[float, float, str]]:
        self._ensure_maze_graph()
        pose = self._get_world_pose()
        if not self.maze_cells_xy or pose is None:
            return None
        wx, wy, _ = pose
        best_k = None
        best_d = 999.0
        for k, (cx, cy) in self.maze_cells_xy.items():
            d = math.hypot(wx - cx, wy - cy)
            if d < best_d:
                best_d = d
                best_k = k
        if best_k is None:
            return None

        # Go-to-goal mode: steer along the shortest cell route to the goal (re-planned from the
        # current cell every call, so after dodging an obstacle the car simply rejoins the route).
        if bool(self.get_parameter('follow_path').value) and self.goal_world_xy is not None:
            gx, gy = self.goal_world_xy
            goal_k = nearest_cell(self.maze_cells_xy, gx, gy)
            if self.optimal_len_m is None:
                full = plan_cell_path(self.maze_adj, best_k, goal_k)
                if full is not None:
                    self.optimal_len_m = path_length(self.maze_cells_xy, full)
            route = plan_cell_path(self.maze_adj, best_k, goal_k)
            if route is not None and len(route) >= 2:
                cx, cy = self.maze_cells_xy[best_k]
                nx, ny = self.maze_cells_xy[route[1]]
                return math.atan2(ny - cy, nx - cx), best_d, route[1]
            if route is not None:  # already inside the goal cell: aim straight at the goal point
                return math.atan2(gy - wy, gx - wx), best_d, goal_k

        if best_d <= 0.34:
            self.maze_visited_rc.add(best_k)

            if len(self.maze_visited_rc) >= len(self.maze_cells_xy):
                # If a goal is known, keep all cells visited except goal cell so BFS heads straight to goal
                goal_k = None
                if self.goal_world_xy is not None:
                    gx, gy = self.goal_world_xy
                    goal_k = min(
                        self.maze_cells_xy.keys(),
                        key=lambda k: math.hypot(gx - self.maze_cells_xy[k][0], gy - self.maze_cells_xy[k][1]),
                    )
                if goal_k is not None and goal_k != best_k:
                    self.maze_visited_rc = set(self.maze_cells_xy.keys()) - {goal_k}
                else:
                    self.maze_visited_rc = {best_k}

        # BFS from best_k to nearest unvisited cell in maze_adj
        q = deque([(best_k, [])])
        seen = {best_k}
        next_k = None
        while q:
            cur, path = q.popleft()
            if cur not in self.maze_visited_rc and path:
                next_k = path[0]
                break
            for nb in self.maze_adj.get(cur, []):
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, path + [nb]))
        if next_k is None:
            return None
        cx, cy = self.maze_cells_xy[best_k]
        nx, ny = self.maze_cells_xy[next_k]
        desired_world_yaw = math.atan2(ny - cy, nx - cx)
        return desired_world_yaw, best_d, next_k

    def on_odom(self, msg: Odometry) -> None:
        t = self._now_sec()
        if t <= 0.0:
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        self.current_odom_xy = (x, y)
        self.current_odom_yaw = yaw
        wpose = self._get_world_pose()
        wx, wy, wyaw = wpose if wpose is not None else (x, y, yaw)
        self.odom_history.append((t, wx, wy, wyaw))

        # Travelled distance + goal arrival check
        if self.last_travel_xy is not None:
            step = math.hypot(wx - self.last_travel_xy[0], wy - self.last_travel_xy[1])
            if step <= 0.80:
                self.travel_m += step
        self.last_travel_xy = (wx, wy)
        if (
            not self.goal_reached
            and time.monotonic() >= self.goal_check_after_wall
            and self.goal_world_xy is not None
            and bool(self.get_parameter('follow_path').value)
            and math.hypot(wx - self.goal_world_xy[0], wy - self.goal_world_xy[1])
            <= float(self.get_parameter('goal_tolerance').value)
        ):
            self.goal_reached = True
            self.goal_reached_pub.publish(Bool(data=True))
            opt = self.optimal_len_m
            eff = f'{opt / self.travel_m:.2f}' if (opt and self.travel_m > 0.0) else 'n/a'
            self.get_logger().info(
                f'[GOAL_REACHED] t={t:.1f}s travelled={self.travel_m:.2f}m '
                f'optimal={opt if opt is None else round(opt, 2)}m efficiency={eff}'
            )
        pitch = max(0.5, float(self.get_parameter('maze_cell_pitch').value))
        cell = (int(round(wx / pitch)), int(round(wy / pitch)))
        if cell != self.current_coarse_cell:
            self.current_coarse_cell = cell
            self.coarse_visit_counts[cell] = self.coarse_visit_counts.get(cell, 0) + 1
        if bool(self.get_parameter('maze_explore_mode').value):
            self._ensure_maze_graph()
            self._next_unvisited_guidance()
        self._watchdog_timer_cb()

    def on_obstacle_class(self, msg: String) -> None:
        text = msg.data.strip()
        if ':' not in text:
            self.get_logger().warning(
                f'Invalid /obstacle_class format "{text}". Expected "label:confidence".'
            )
            return
        parts = text.split(':', 1)
        label = parts[0].strip().lower()
        try:
            conf = float(parts[1].strip())
        except ValueError:
            self.get_logger().warning(
                f'Invalid confidence value in /obstacle_class "{text}".'
            )
            return

        if label not in VALID_LABELS:
            self.get_logger().warning(
                f'Unknown obstacle label "{label}". Allowed: {sorted(VALID_LABELS)}.'
            )
            return

        self.raw_class_label = label
        self.raw_class_conf = conf
        self.last_class_msg_time = self._now_sec()

    def _resolve_active_class(self, now_sec: float) -> str:
        timeout = float(self.get_parameter('class_timeout_sec').value)
        min_conf = float(self.get_parameter('min_confidence').value)

        if self.last_class_msg_time is None or (now_sec - self.last_class_msg_time) > timeout:
            resolved = 'none'
        elif self.raw_class_label == 'none':
            resolved = 'none'
        elif self.raw_class_conf < min_conf:
            # Low confidence -> treat as generic static obstacle (same behavior as box)
            resolved = 'box'
        else:
            resolved = self.raw_class_label

        if resolved != self.active_class:
            self.get_logger().info(
                f'Obstacle class changed: [{self.active_class}] -> [{resolved}] '
                f'(raw="{self.raw_class_label}:{self.raw_class_conf:.2f}")'
            )
            self.active_class = resolved
        return resolved

    def _get_class_thresholds(self, cls_name: str) -> Tuple[float, float, float]:
        slowdown = float(self.get_parameter(f'{cls_name}_slowdown_dist').value)
        turn_enter = float(self.get_parameter(f'{cls_name}_turn_enter_dist').value)
        turn_exit = float(self.get_parameter(f'{cls_name}_turn_exit_dist').value)
        return slowdown, turn_enter, turn_exit

    def _edge_offset_at_angle(self, angle_rad: float) -> float:
        """Compute distance from LiDAR center to robot bounding box edge at ray angle."""
        lidar_ox = float(self.get_parameter('lidar_offset_x').value)
        front_edge = float(self.get_parameter('front_edge_offset').value) - lidar_ox
        rear_edge = float(self.get_parameter('rear_edge_offset').value) + lidar_ox
        side_edge = float(self.get_parameter('side_edge_offset').value)

        ca = math.cos(angle_rad)
        sa = abs(math.sin(angle_rad))
        lx = front_edge if ca >= 0.0 else rear_edge
        dx = lx / max(abs(ca), 1e-3)
        dy = side_edge / max(sa, 1e-3)
        return min(dx, dy)

    def _preprocess_scan(
        self, msg: LaserScan
    ) -> Tuple[float, float, float, float, float]:
        """
        Filter scan and compute distances from robot edge for each sector.

        Policy on inf/NaN/out-of-range:
          - Values < scan_range_min (0.05m) are discarded (sensor blind-spot / self-hit noise).
          - Values that are inf, NaN, or > scan_range_max (12.0m) are replaced with scan_range_max
            because in open rays or beyond max range, the direction is unobstructed up to range_max.
        """
        r_min = float(self.get_parameter('scan_range_min').value)
        r_max = float(self.get_parameter('scan_range_max').value)

        front_half_rad = math.radians(float(self.get_parameter('front_angle_deg').value))
        side_min_rad = math.radians(float(self.get_parameter('side_angle_min_deg').value))
        side_max_rad = math.radians(float(self.get_parameter('side_angle_max_deg').value))
        rear_rad = math.radians(float(self.get_parameter('rear_angle_deg').value))
        emerg_half_rad = math.radians(float(self.get_parameter('emergency_angle_deg').value))

        front_vals: List[float] = []
        left_vals: List[float] = []
        right_vals: List[float] = []
        rear_vals: List[float] = []
        emerg_vals: List[float] = []

        angle = msg.angle_min
        inc = msg.angle_increment

        for raw_r in msg.ranges:
            if math.isnan(raw_r) or math.isinf(raw_r) or raw_r > r_max:
                r = r_max
            elif raw_r < r_min:
                angle += inc
                continue
            else:
                r = raw_r

            edge_dist = max(0.0, r - self._edge_offset_at_angle(angle))

            if -front_half_rad <= angle <= front_half_rad:
                front_vals.append(edge_dist)
            if side_min_rad < angle <= side_max_rad:
                left_vals.append(edge_dist)
            elif -side_max_rad <= angle < -side_min_rad:
                right_vals.append(edge_dist)
            if abs(angle) >= rear_rad:
                rear_vals.append(edge_dist)
            if -emerg_half_rad <= angle <= emerg_half_rad:
                emerg_vals.append(edge_dist)

            angle += inc

        front_min = min(front_vals) if front_vals else r_max
        left_med = statistics.median(left_vals) if left_vals else r_max
        right_med = statistics.median(right_vals) if right_vals else r_max
        rear_min = min(rear_vals) if rear_vals else r_max
        emerg_min = min(emerg_vals) if emerg_vals else r_max

        return front_min, left_med, right_med, rear_min, emerg_min

    def _sector_median(self, msg: LaserScan, center_deg: float, half_deg: float) -> float:
        r_min = float(self.get_parameter('scan_range_min').value)
        r_max = float(self.get_parameter('scan_range_max').value)
        lo = math.radians(center_deg - half_deg)
        hi = math.radians(center_deg + half_deg)
        vals: List[float] = []
        angle = msg.angle_min
        inc = msg.angle_increment
        for raw_r in msg.ranges:
            if lo <= angle <= hi:
                if math.isnan(raw_r) or math.isinf(raw_r) or raw_r > r_max:
                    r = r_max
                elif raw_r < r_min:
                    angle += inc
                    continue
                else:
                    r = raw_r
                vals.append(max(0.0, r - self._edge_offset_at_angle(angle)))
            angle += inc
        return statistics.median(vals) if vals else 0.0

    def _cell_visits_at(self, wx: float, wy: float) -> int:
        pitch = max(0.5, float(self.get_parameter('maze_cell_pitch').value))
        return self.coarse_visit_counts.get((int(round(wx / pitch)), int(round(wy / pitch))), 0)

    def _dir_visit_score(self, x: float, y: float, ang: float, clear_m: float) -> Tuple[int, int]:
        pitch = max(0.5, float(self.get_parameter('maze_cell_pitch').value))
        v1 = self._cell_visits_at(x + pitch * math.cos(ang), y + pitch * math.sin(ang))
        v2 = (
            self._cell_visits_at(x + 2.0 * pitch * math.cos(ang), y + 2.0 * pitch * math.sin(ang))
            if clear_m >= (1.5 * pitch)
            else v1
        )
        return (v1, v2)

    def _choose_turn_direction(self, left_dist: float, right_dist: float, msg: Optional[LaserScan] = None) -> int:
        open_dist = float(self.get_parameter('both_sides_open_dist').value)
        streak_limit = int(self.get_parameter('same_turn_streak_limit').value)
        maze_mode = bool(self.get_parameter('maze_explore_mode').value)
        self.target_turn_yaw = None

        if maze_mode:
            pose = self._get_world_pose()
            guidance = self._next_unvisited_guidance()
            if pose is not None and guidance is not None:
                desired_world_yaw, cell_dist, _ = guidance
                cur_wyaw = pose[2]
                diff = self._norm_ang(desired_world_yaw - cur_wyaw)
                left_90 = self._sector_median(msg, 88.0, 16.0) if msg is not None else left_dist
                right_90 = self._sector_median(msg, -88.0, 16.0) if msg is not None else right_dist
                if abs(diff) >= 0.65 and cell_dist <= 0.45:
                    if abs(diff) >= 2.3:
                        self.target_turn_yaw = desired_world_yaw
                        self.same_turn_streak = 1
                        return 1 if left_dist >= right_dist else -1
                    if diff > 0.0 and (left_90 >= 0.58 or left_dist >= 0.45):
                        self.target_turn_yaw = desired_world_yaw
                        self.same_turn_streak = 1
                        return 1
                    if diff < 0.0 and (right_90 >= 0.58 or right_dist >= 0.45):
                        self.target_turn_yaw = desired_world_yaw
                        self.same_turn_streak = 1
                        return -1

        pose_for_visit = self._get_world_pose() if maze_mode else None
        if (
            maze_mode
            and pose_for_visit is not None
            and left_dist >= open_dist
            and right_dist >= open_dist
        ):
            x, y, yaw = pose_for_visit
            l_score = self._dir_visit_score(x, y, yaw + math.pi / 2.0, left_dist)
            r_score = self._dir_visit_score(x, y, yaw - math.pi / 2.0, right_dist)
            if l_score != r_score:
                chosen = 1 if l_score < r_score else -1
                self.same_turn_streak = 1
                return chosen

        preferred = 1 if left_dist >= right_dist else -1
        alt_clearance = float(self.get_parameter('min_alt_turn_clearance').value)
        opposite_dist = right_dist if preferred > 0 else left_dist

        if (
            left_dist >= open_dist
            and right_dist >= open_dist
            and preferred == self.turn_dir
            and self.same_turn_streak >= streak_limit
        ):
            chosen = -preferred
            self.same_turn_streak = 1
            return chosen

        # Anti-circling rule: if the robot has turned in the exact same direction >= (streak_limit + 2)
        # times in a row (e.g. orbiting a pillar or wall where one side is < open_dist), flip direction
        # if the opposite side has safe clearance (>= min_alt_turn_clearance).
        if (
            preferred == self.turn_dir
            and self.same_turn_streak >= (streak_limit + 2)
            and opposite_dist >= alt_clearance
        ):
            chosen = -preferred
            self.same_turn_streak = 1
            return chosen

        if preferred == self.turn_dir:
            self.same_turn_streak += 1
        else:
            self.same_turn_streak = 1
        return preferred

    def _is_stuck_in_window(self, now_sec: float) -> bool:
        window_sec = float(self.get_parameter('stuck_window_sec').value)
        min_moved = float(self.get_parameter('stuck_min_moved_m').value)

        if not self.odom_history or self.current_odom_xy is None:
            return False

        oldest_x, oldest_y = None, None
        for entry in self.odom_history:
            t, x, y = entry[0], entry[1], entry[2]
            if (now_sec - t) >= window_sec:
                oldest_x, oldest_y = x, y
            else:
                break

        if oldest_x is None:
            return False

        latest = self.odom_history[-1]
        disp = math.hypot(latest[1] - oldest_x, latest[2] - oldest_y)
        return disp < min_moved

    def _is_looping_in_window(self, now_sec: float) -> bool:
        """Detect medium-radius circling / closed-loop oscillation that exceeds the 6s stuck threshold."""
        if (now_sec - self.last_loop_escape_time) < 10.0 or len(self.odom_history) < 20:
            return False
        loop_win = float(self.get_parameter('loop_window_sec').value)
        min_travel = float(self.get_parameter('loop_min_travel_m').value)
        max_net_disp = float(self.get_parameter('loop_max_net_disp_m').value)

        pts = [e for e in self.odom_history if (now_sec - e[0]) <= loop_win]
        if len(pts) < 15 or (pts[-1][0] - pts[0][0]) < (loop_win * 0.85):
            return False

        path_len = 0.0
        cum_yaw = 0.0
        for i in range(1, len(pts)):
            step = math.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2])
            if step < 0.8:
                path_len += step
            cum_yaw += self._norm_ang(pts[i][3] - pts[i - 1][3])

        net_disp = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
        if path_len >= min_travel and net_disp < max_net_disp:
            return True
        if path_len >= (min_travel * 0.8) and abs(cum_yaw) >= (2.15 * math.pi) and net_disp < (max_net_disp * 1.45):
            return True
        return False

    def _transition_to(self, new_state: str, now_sec: float, reason: str) -> None:
        if new_state != self.state:
            self.get_logger().info(
                f'State transition: [{self.state}] -> [{new_state}] | Reason: {reason}'
            )
            self.state = new_state
            self.state_enter_time = now_sec
            if new_state == 'RECOVER':
                self.odom_history.clear()

    def on_scan(self, msg: LaserScan) -> None:
        now_sec = self._now_sec()
        if now_sec <= 0.0:
            now_sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        if self.scan_lost_active:
            wall_dur = (
                (time.monotonic() - self.last_scan_wall_time)
                if self.last_scan_wall_time is not None
                else 0.0
            )
            sim_dur = (
                (now_sec - self.last_scan_sim_time)
                if (self.last_scan_sim_time is not None and now_sec >= self.last_scan_sim_time)
                else 0.0
            )
            lost_dur = max(wall_dur, sim_dur)
            self.scan_lost_active = False
            self.get_logger().info(
                f'[WATCHDOG] /scan recovered after {lost_dur:.2f}s. Resuming state [{self.state}].'
            )

        self.last_scan_sim_time = now_sec
        self.last_scan_wall_time = time.monotonic()

        if self.paused:
            self.prev_cmd_lin = 0.0
            self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data='PAUSED'))
            return

        if self.goal_reached:
            self.prev_cmd_lin = 0.0
            self.prev_cmd_ang = 0.0
            self.cmd_pub.publish(Twist())
            self.state_pub.publish(String(data='GOAL_REACHED'))
            return

        if self.state_enter_time is None:
            self.state_enter_time = now_sec

        dt = 0.1
        if self.prev_scan_time is not None and (now_sec - self.prev_scan_time) > 1e-4:
            dt = min(0.5, now_sec - self.prev_scan_time)
        self.prev_scan_time = now_sec

        # 1. Preprocess LiDAR scan (distances from robot edges)
        front_dist, left_dist, right_dist, rear_dist, emerg_dist = self._preprocess_scan(msg)

        # 2. Resolve active CNN obstacle class & thresholds
        cls_name = self._resolve_active_class(now_sec)
        slowdown_dist, turn_enter_dist, turn_exit_dist = self._get_class_thresholds(cls_name)

        max_lin = float(self.get_parameter('max_linear_speed').value)
        min_lin = float(self.get_parameter('min_linear_speed').value)
        turn_ang = float(self.get_parameter('turn_angular_speed').value)
        turn_lin = float(self.get_parameter('turn_linear_speed').value)
        emerg_stop_dist = float(self.get_parameter('emergency_stop_dist').value)
        rear_safe_dist = float(self.get_parameter('rear_safe_dist').value)
        narrow_dist = float(self.get_parameter('both_sides_narrow_dist').value)
        side_repel_dist = float(self.get_parameter('side_repel_dist').value)
        side_repel_gain = float(self.get_parameter('side_repel_gain').value)
        max_turn_dur = float(self.get_parameter('max_turn_duration_sec').value)
        rec_back_spd = float(self.get_parameter('recover_backup_speed').value)
        rec_back_dur = float(self.get_parameter('recover_backup_duration_sec').value)
        rec_turn_spd = float(self.get_parameter('recover_turn_speed').value)
        rec_turn_dur = float(self.get_parameter('recover_turn_duration_sec').value)
        max_recovers = int(self.get_parameter('max_consecutive_recovers').value)

        # Detect front distance rate of change for 'vehicle' class
        front_rate = 0.0
        if self.prev_front_dist is not None:
            rel_vel = (front_dist - self.prev_front_dist) / dt + self.prev_cmd_lin
            front_rate = abs(rel_vel)
        self.prev_front_dist = front_dist

        target_lin = 0.0
        target_ang = 0.0
        sub_status = ''

        person_wait = False
        vehicle_wait = False
        if cls_name == 'person':
            person_stop = float(self.get_parameter('person_stop_dist').value)
            if (
                front_dist < person_stop
                and emerg_dist >= emerg_stop_dist
                and not bool(self.get_parameter('maze_explore_mode').value)
            ):
                person_wait = True
        elif cls_name == 'vehicle':
            veh_thresh = float(self.get_parameter('vehicle_motion_speed_thresh').value)
            if front_dist < slowdown_dist and front_rate > veh_thresh and emerg_dist >= emerg_stop_dist:
                vehicle_wait = True

        # 3. State Machine transitions & outputs
        state_elapsed = now_sec - self.state_enter_time

        if self.state == 'FORWARD':
            if left_dist < narrow_dist and right_dist < narrow_dist and front_dist < turn_enter_dist:
                self.consecutive_recovers = 1
                self.recover_turn_dir = 1 if left_dist >= right_dist else -1
                self._transition_to(
                    'RECOVER',
                    now_sec,
                    f'both sides narrow (L={left_dist:.2f}m, R={right_dist:.2f}m, F={front_dist:.2f}m)',
                )
            elif not person_wait and not vehicle_wait and self._is_stuck_in_window(now_sec):
                self.consecutive_recovers += 1
                self.recover_turn_dir = 1 if left_dist >= right_dist else -1
                self._transition_to(
                    'RECOVER',
                    now_sec,
                    f'robot stuck in FORWARD (recover #{self.consecutive_recovers})',
                )
            elif not person_wait and not vehicle_wait and self._is_looping_in_window(now_sec):
                self.last_loop_escape_time = now_sec
                self.odom_history.clear()
                self.turn_dir = -self.turn_dir if (right_dist if self.turn_dir > 0 else left_dist) >= narrow_dist else (1 if left_dist >= right_dist else -1)
                self.same_turn_streak = 1
                self.min_turn_until_time = now_sec + 0.75
                dir_str = 'LEFT' if self.turn_dir > 0 else 'RIGHT'
                self._transition_to(
                    'TURN',
                    now_sec,
                    f'loop/circling trajectory detected -> escaping via {dir_str} turn',
                )
            elif person_wait:
                target_lin = 0.0
                target_ang = 0.0
                sub_status = 'WAIT_PERSON'
            elif vehicle_wait:
                target_lin = 0.0
                target_ang = 0.0
                sub_status = 'WAIT_MOVING_VEHICLE'
            elif front_dist < turn_enter_dist or emerg_dist < emerg_stop_dist:
                self.turn_dir = self._choose_turn_direction(left_dist, right_dist, msg)
                self.min_turn_until_time = (
                    (now_sec + 0.65) if self.target_turn_yaw is not None else 0.0
                )
                dir_str = 'LEFT' if self.turn_dir > 0 else 'RIGHT'
                self._transition_to(
                    'TURN',
                    now_sec,
                    f'front={front_dist:.2f}m < {turn_enter_dist:.2f}m (emerg={emerg_dist:.2f}m), '
                    f'chose {dir_str} (L={left_dist:.2f}m, R={right_dist:.2f}m)',
                )
            else:
                if state_elapsed > 2.0:
                    self.consecutive_recovers = 0

                branched = False
                maze_mode = bool(self.get_parameter('maze_explore_mode').value)
                guidance = self._next_unvisited_guidance() if maze_mode else None
                pose = self._get_world_pose() if maze_mode else None

                if (
                    maze_mode
                    and guidance is not None
                    and pose is not None
                    and (now_sec - self.last_branch_turn_time) >= 1.4
                ):
                    desired_world_yaw, cell_dist, next_k = guidance
                    cur_wyaw = pose[2]
                    if cell_dist <= 0.28:
                        diff = self._norm_ang(desired_world_yaw - cur_wyaw)
                        left_90 = self._sector_median(msg, 88.0, 16.0)
                        right_90 = self._sector_median(msg, -88.0, 16.0)
                        can_turn_left = 0.70 <= diff <= 2.30 and left_90 >= 0.62
                        can_turn_right = -2.30 <= diff <= -0.70 and right_90 >= 0.62
                        can_reverse = abs(diff) > 2.30
                        if can_turn_left or can_turn_right or can_reverse:
                            if can_reverse and not (can_turn_left or can_turn_right):
                                self.turn_dir = 1 if left_dist >= right_dist else -1
                                self.min_turn_until_time = now_sec + 1.35
                            else:
                                self.turn_dir = 1 if diff > 0.0 else -1
                                self.min_turn_until_time = now_sec + 0.65
                            self.target_turn_yaw = desired_world_yaw
                            self.last_branch_turn_time = now_sec
                            dir_str = 'LEFT' if self.turn_dir > 0 else 'RIGHT'
                            self._transition_to(
                                'TURN',
                                now_sec,
                                f'maze BFS turn {dir_str} toward cell {next_k} '
                                f'(L90={left_90:.2f}m, R90={right_90:.2f}m)',
                            )
                            branched = True

                if not branched:
                    if front_dist >= slowdown_dist:
                        target_lin = max_lin
                    else:
                        ratio = (front_dist - turn_enter_dist) / max(
                            0.05, slowdown_dist - turn_enter_dist
                        )
                        ratio = max(0.0, min(1.0, ratio))
                        target_lin = min_lin + ratio * (max_lin - min_lin)

                    steer = 0.0
                    if maze_mode:
                        fl_45 = self._sector_median(msg, 38.0, 14.0)
                        fr_45 = self._sector_median(msg, -38.0, 14.0)
                        eff_l = min(left_dist, fl_45)
                        eff_r = min(right_dist, fr_45)
                        if eff_l < side_repel_dist or eff_r < side_repel_dist:
                            steer = max(-0.85, min(0.85, side_repel_gain * (eff_l - eff_r)))
                        if guidance is not None and pose is not None and min(eff_l, eff_r) >= 0.25:
                            yaw_err = self._norm_ang(guidance[0] - pose[2])
                            if abs(yaw_err) < 0.65:
                                steer = max(-0.85, min(0.85, steer + 0.55 * yaw_err))
                    else:
                        if left_dist < side_repel_dist or right_dist < side_repel_dist:
                            diff = left_dist - right_dist
                            steer = max(-0.7, min(0.7, side_repel_gain * diff))
                        room_yaw = self._room_path_guidance()
                        pose_r = self._get_world_pose() if room_yaw is not None else None
                        if room_yaw is not None and pose_r is not None and min(left_dist, right_dist) >= 0.28:
                            yaw_err = self._norm_ang(room_yaw - pose_r[2])
                            steer = max(-0.85, min(0.85, steer + 0.65 * yaw_err))
                    target_ang = steer

        if self.state == 'TURN':
            state_elapsed = now_sec - self.state_enter_time
            pose_turn = self._get_world_pose() if bool(self.get_parameter('maze_explore_mode').value) else None
            cur_wyaw = pose_turn[2] if pose_turn is not None else self.current_odom_yaw
            aligned_err = (
                abs(self._norm_ang(self.target_turn_yaw - cur_wyaw))
                if self.target_turn_yaw is not None
                else 0.0
            )
            yaw_aligned = True
            if self.target_turn_yaw is not None and state_elapsed < 2.8:
                yaw_aligned = aligned_err <= 0.26
            can_exit_turn = (
                (yaw_aligned and front_dist >= turn_exit_dist)
                or (
                    self.target_turn_yaw is not None
                    and aligned_err <= 0.20
                    and front_dist >= (turn_enter_dist + 0.12)
                )
            )
            if left_dist < narrow_dist and right_dist < narrow_dist and front_dist < turn_enter_dist:
                self.consecutive_recovers += 1
                self.recover_turn_dir = self.turn_dir
                self.target_turn_yaw = None
                self._transition_to(
                    'RECOVER',
                    now_sec,
                    f'both sides narrow during TURN (L={left_dist:.2f}m, R={right_dist:.2f}m)',
                )
            elif state_elapsed > max_turn_dur:
                self.consecutive_recovers += 1
                self.recover_turn_dir = -self.turn_dir
                self.target_turn_yaw = None
                self._transition_to(
                    'RECOVER',
                    now_sec,
                    f'TURN exceeded {max_turn_dur:.1f}s (recover #{self.consecutive_recovers})',
                )
            elif (
                now_sec >= self.min_turn_until_time
                and can_exit_turn
                and emerg_dist >= (emerg_stop_dist + 0.05)
            ):
                self.target_turn_yaw = None
                self._transition_to(
                    'FORWARD',
                    now_sec,
                    f'front cleared ({front_dist:.2f}m >= exit {turn_exit_dist:.2f}m)',
                )
                target_lin = min_lin
                target_ang = 0.0
            else:
                target_lin = turn_lin
                target_ang = self.turn_dir * turn_ang

        if self.state == 'RECOVER':
            state_elapsed = now_sec - self.state_enter_time
            if self.consecutive_recovers > max_recovers:
                self.get_logger().warning(
                    f'Reached max_consecutive_recovers ({max_recovers}). '
                    f'Executing extended escape turn and resetting counter to prevent infinite loop.'
                )
                self.consecutive_recovers = 0
                self.recover_turn_dir = -self.recover_turn_dir

            total_rec_dur = rec_back_dur + rec_turn_dur
            if state_elapsed < rec_back_dur:
                if rear_dist > rear_safe_dist:
                    target_lin = -rec_back_spd
                    target_ang = 0.0
                else:
                    target_lin = 0.0
                    target_ang = self.recover_turn_dir * rec_turn_spd
                sub_status = 'BACKUP'
            elif state_elapsed < total_rec_dur:
                target_lin = 0.0
                target_ang = self.recover_turn_dir * rec_turn_spd
                sub_status = 'SPIN'
            else:
                self.turn_dir = 1 if left_dist >= right_dist else -1
                self._transition_to(
                    'FORWARD',
                    now_sec,
                    f'RECOVER sequence complete (F={front_dist:.2f}m, L={left_dist:.2f}m, R={right_dist:.2f}m)',
                )
                target_lin = 0.0
                target_ang = 0.0

        # 4. HIGHEST PRIORITY SAFETY LAYER (LiDAR emergency rule)
        emerg_rev_spd = float(self.get_parameter('emerg_reverse_speed').value)
        if emerg_dist < emerg_stop_dist:
            if target_lin > 0.0:
                target_lin = 0.0
            if self.state != 'RECOVER':
                if emerg_dist < (emerg_stop_dist * 0.75) and rear_dist > rear_safe_dist:
                    target_lin = -emerg_rev_spd
                if abs(target_ang) < 0.5:
                    target_ang = self.turn_dir * turn_ang
            sub_status = 'EMERGENCY_BRAKE'

        if target_lin < 0.0 and rear_dist < rear_safe_dist:
            target_lin = 0.0

        # 5. Smooth velocity commands & clamp to robot limits
        max_lin_acc = float(self.get_parameter('max_linear_accel').value)
        max_ang_acc = float(self.get_parameter('max_angular_accel').value)
        lin_clamp = float(self.get_parameter('max_linear_clamp').value)
        ang_clamp = float(self.get_parameter('max_angular_clamp').value)

        if target_lin <= 0.0 and emerg_dist < emerg_stop_dist:
            cmd_lin = target_lin
        else:
            max_dv = max_lin_acc * dt
            cmd_lin = max(
                self.prev_cmd_lin - max_dv, min(self.prev_cmd_lin + max_dv, target_lin)
            )

        max_dw = max_ang_acc * dt
        cmd_ang = max(
            self.prev_cmd_ang - max_dw, min(self.prev_cmd_ang + max_dw, target_ang)
        )

        cmd_lin = max(-lin_clamp, min(lin_clamp, cmd_lin))
        cmd_ang = max(-ang_clamp, min(ang_clamp, cmd_ang))

        self.prev_cmd_lin = cmd_lin
        self.prev_cmd_ang = cmd_ang

        twist = Twist()
        twist.linear.x = float(cmd_lin)
        twist.angular.z = float(cmd_ang)
        self.cmd_pub.publish(twist)

        state_msg = String()
        extra = f':{sub_status}' if sub_status else ''
        state_msg.data = f'{self.state}{extra} (class={cls_name}, F={front_dist:.2f}m)'
        self.state_pub.publish(state_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AvoidObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            stop_msg = Twist()
            node.cmd_pub.publish(stop_msg)
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
