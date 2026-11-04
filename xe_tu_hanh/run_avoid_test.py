#!/usr/bin/env python3
"""
Automated headless verification script for Step 2 (Node A: avoid_obstacle).

Tests:
  1-3. Run avoid:=true across seeds [0, 1, 7, 42], each for 180.0 simulation seconds.
       Report:
         - Number of collisions (min LiDAR ray < collision_threshold_m)
         - Minimum LiDAR distance (from center and from robot edge)
         - Total distance traveled (from /odom)
         - Visited 0.5m grid cells & room coverage percentage
         - Number of RECOVER state entries
         - Longest time stuck (displacement < 0.3m over a 15.0s sliding window)
  4-5. Fake CNN topic (/obstacle_class) & fault-injection test using `ros2 topic pub`.
"""

import argparse
from collections import deque
import math
import os
import signal
import subprocess
import time
from typing import Dict, Optional, Set, Tuple

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String


class AvoidTestMonitor(Node):
    """Monitor node collecting metrics in simulation time."""

    def __init__(self, collision_thresh_m: float = 0.175, grid_size_m: float = 0.5) -> None:
        super().__init__('avoid_test_monitor')
        self.declare_parameter('collision_threshold_m', collision_thresh_m)
        self.declare_parameter('grid_cell_size_m', grid_size_m)

        self.collision_thresh = float(self.get_parameter('collision_threshold_m').value)
        self.grid_size = float(self.get_parameter('grid_cell_size_m').value)

        self.sim_time: Optional[float] = None
        self.start_sim_time: Optional[float] = None

        self.min_lidar_raw: float = 999.0
        self.min_edge_clearance: float = 999.0
        self.collision_count: int = 0
        self.in_collision: bool = False

        self.total_distance: float = 0.0
        self.last_odom_xy: Optional[Tuple[float, float]] = None
        self.visited_cells_exact: Set[Tuple[int, int]] = set()
        self.visited_cells_footprint: Set[Tuple[int, int]] = set()
        self.visited_cells_corridor: Set[Tuple[int, int]] = set()

        self.recover_count: int = 0
        self.last_base_state: str = 'FORWARD'
        self.latest_state_str: str = ''
        self.latest_cmd_lin: float = 0.0
        self.latest_cmd_ang: float = 0.0
        self.latest_front_raw: float = 999.0

        # Sliding 15s window for stuck measurement: (sim_t, x, y)
        self.odom_window: deque = deque()
        self.stuck_start_sim_time: Optional[float] = None
        self.max_stuck_duration: float = 0.0

        self.create_subscription(Clock, '/clock', self.on_clock, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(String, '/avoid_state', self.on_state, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)

    def _edge_offset(self, angle_rad: float) -> float:
        ca = math.cos(angle_rad)
        sa = abs(math.sin(angle_rad))
        lx = 0.16 if ca >= 0.0 else 0.15
        return min(lx / max(abs(ca), 1e-3), 0.12 / max(sa, 1e-3))

    def on_clock(self, msg: Clock) -> None:
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        self.sim_time = t
        if self.start_sim_time is None and self.last_odom_xy is not None:
            self.start_sim_time = t

    def on_cmd(self, msg: Twist) -> None:
        self.latest_cmd_lin = msg.linear.x
        self.latest_cmd_ang = msg.angular.z

    def on_state(self, msg: String) -> None:
        self.latest_state_str = msg.data
        base = msg.data.split('(')[0].split(':')[0].strip()
        if base == 'RECOVER' and self.last_base_state != 'RECOVER':
            self.recover_count += 1
        self.last_base_state = base

    def on_scan(self, msg: LaserScan) -> None:
        if self.start_sim_time is None:
            return
        min_raw = 999.0
        min_edge = 999.0
        angle = msg.angle_min
        inc = msg.angle_increment
        for r in msg.ranges:
            if math.isfinite(r) and 0.05 <= r <= 12.0:
                if r < min_raw:
                    min_raw = r
                edge_d = max(0.0, r - self._edge_offset(angle))
                if edge_d < min_edge:
                    min_edge = edge_d
            angle += inc

        if len(msg.ranges) > 180 and math.isfinite(msg.ranges[180]):
            self.latest_front_raw = msg.ranges[180]

        if min_raw < self.min_lidar_raw:
            self.min_lidar_raw = min_raw
        if min_edge < self.min_edge_clearance:
            self.min_edge_clearance = min_edge

        if min_raw < self.collision_thresh:
            if not self.in_collision:
                self.collision_count += 1
                self.in_collision = True
        elif min_raw > (self.collision_thresh + 0.03):
            self.in_collision = False

    def on_odom(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if self.last_odom_xy is not None:
            step = math.hypot(x - self.last_odom_xy[0], y - self.last_odom_xy[1])
            # Ignore unphysical jump on startup
            if step < 1.0:
                self.total_distance += step
        self.last_odom_xy = (x, y)

        if self.sim_time is not None and self.start_sim_time is None:
            self.start_sim_time = self.sim_time

        gx = int(math.floor((x + 4.0) / self.grid_size))
        gy = int(math.floor((y + 4.0) / self.grid_size))
        if 0 <= gx < 16 and 0 <= gy < 16:
            self.visited_cells_exact.add((gx, gy))

        for dx_idx in range(-3, 4):
            for dy_idx in range(-3, 4):
                nx, ny = gx + dx_idx, gy + dy_idx
                if 0 <= nx < 16 and 0 <= ny < 16:
                    cx = -4.0 + (nx + 0.5) * self.grid_size
                    cy = -4.0 + (ny + 0.5) * self.grid_size
                    d = math.hypot(x - cx, y - cy)
                    if d <= 0.55:
                        self.visited_cells_footprint.add((nx, ny))
                    if d <= 1.25:
                        self.visited_cells_corridor.add((nx, ny))

        if self.sim_time is None or self.start_sim_time is None:
            return
        t = self.sim_time
        self.odom_window.append((t, x, y))
        while self.odom_window and (t - self.odom_window[0][0]) > 15.5:
            self.odom_window.popleft()

        if (t - self.start_sim_time) >= 15.0 and self.odom_window:
            ref_t, ref_x, ref_y = self.odom_window[0]
            for st, sx, sy in self.odom_window:
                if (t - st) >= 14.8:
                    ref_t, ref_x, ref_y = st, sx, sy
                else:
                    break
            if (t - ref_t) >= 14.5:
                disp_15s = math.hypot(x - ref_x, y - ref_y)
                if disp_15s < 0.30:
                    if self.stuck_start_sim_time is None:
                        self.stuck_start_sim_time = t
                    stuck_dur = t - self.stuck_start_sim_time
                    if stuck_dur > self.max_stuck_duration:
                        self.max_stuck_duration = stuck_dur
                else:
                    self.stuck_start_sim_time = None


def kill_sim_processes() -> None:
    patterns = [
        '[g]z-sim',
        '[g]z sim',
        '[r]viz2',
        '[p]arameter_bridge',
        '[s]tatic_transform_publisher',
        '[a]void_obstacle',
        '[o]bstacle_class',
    ]
    for pat in patterns:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    time.sleep(2.0)


def run_seed_trial(seed: int, duration_sim_sec: float, rtf: float, collision_thresh: float) -> Dict:
    kill_sim_processes()
    cmd = [
        'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
        f'seed:={seed}',
        'gui:=false',
        'rviz:=false',
        'avoid:=true',
        f'rtf:={rtf}',
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )
    time.sleep(4.0)

    node = AvoidTestMonitor(collision_thresh_m=collision_thresh, grid_size_m=0.5)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.sim_time is not None and node.start_sim_time is not None:
                elapsed = node.sim_time - node.start_sim_time
                if elapsed >= duration_sim_sec:
                    break
    finally:
        total_interior_cells = 196
        exact_cnt = len(node.visited_cells_exact)
        foot_cnt = len(node.visited_cells_footprint)
        corr_cnt = min(total_interior_cells, len(node.visited_cells_corridor))
        result = {
            'seed': seed,
            'sim_duration_s': round((node.sim_time or 0.0) - (node.start_sim_time or 0.0), 2),
            'collisions': node.collision_count,
            'min_lidar_raw_m': round(node.min_lidar_raw, 3),
            'min_edge_clearance_m': round(node.min_edge_clearance, 3),
            'total_distance_m': round(node.total_distance, 2),
            'exact_cells': exact_cnt,
            'exact_area_m2': round(exact_cnt * 0.25, 2),
            'swept_cells': foot_cnt,
            'swept_pct': round(100.0 * foot_cnt / total_interior_cells, 1),
            'corridor_cells': corr_cnt,
            'corridor_pct': round(100.0 * corr_cnt / total_interior_cells, 1),
            'recover_entries': node.recover_count,
            'max_stuck_sec': round(node.max_stuck_duration, 2),
        }
        node.destroy_node()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        kill_sim_processes()
    return result


def run_cnn_and_fault_tests() -> None:
    print('\n======================================================================')
    print('TEST 4 & 5: CNN /obstacle_class BEHAVIOR & FAULT INJECTION VERIFICATION')
    print('======================================================================')
    kill_sim_processes()

    cmd = [
        'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
        'seed:=0', 'gui:=false', 'rviz:=false', 'avoid:=true', 'rtf:=1.0',
    ]
    sim_proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )

    node = AvoidTestMonitor()

    def spin_wait(sec: float) -> None:
        t0 = time.time()
        while time.time() - t0 < sec:
            rclpy.spin_once(node, timeout_sec=0.05)

    def wait_for_class_in_state(target_cls: str, max_wait: float = 4.0) -> None:
        t0 = time.time()
        while time.time() - t0 < max_wait:
            rclpy.spin_once(node, timeout_sec=0.05)
            if f'class={target_cls}' in node.latest_state_str:
                break
        spin_wait(0.4)

    while not node.latest_state_str:
        rclpy.spin_once(node, timeout_sec=0.05)
    spin_wait(0.3)
    print(f'[1. Initial no /obstacle_class] state="{node.latest_state_str}", cmd_lin={node.latest_cmd_lin:.3f} m/s')

    # 2. Publish person:0.95 at 3 Hz using `ros2 topic pub -r 3`
    pub_person = subprocess.Popen(
        ['ros2', 'topic', 'pub', '-r', '3', '/obstacle_class', 'std_msgs/msg/String', "{data: 'person:0.95'}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
    )
    wait_for_class_in_state('person')
    print(f'[2. Pub "person:0.95" @ 3Hz]   state="{node.latest_state_str}", cmd_lin={node.latest_cmd_lin:.3f} m/s, cmd_ang={node.latest_cmd_ang:.3f} rad/s')
    try:
        os.killpg(os.getpgid(pub_person.pid), signal.SIGTERM)
    except Exception:
        pass
    subprocess.run(['pkill', '-9', '-f', '[o]bstacle_class'], stderr=subprocess.DEVNULL)

    # 3. Wait > 1.0s without publishing to verify timeout back to none
    wait_for_class_in_state('none', max_wait=3.0)
    print(f'[3. After >1.0s timeout]       state="{node.latest_state_str}", cmd_lin={node.latest_cmd_lin:.3f} m/s')

    # 4. Publish low confidence person:0.40 (< 0.60 -> must fall back to "box")
    pub_low = subprocess.Popen(
        ['ros2', 'topic', 'pub', '-r', '3', '/obstacle_class', 'std_msgs/msg/String', "{data: 'person:0.40'}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
    )
    wait_for_class_in_state('box')
    print(f'[4. Pub "person:0.40" (<0.6)]  state="{node.latest_state_str}", cmd_lin={node.latest_cmd_lin:.3f} m/s')
    try:
        os.killpg(os.getpgid(pub_low.pid), signal.SIGTERM)
    except Exception:
        pass
    subprocess.run(['pkill', '-9', '-f', '[o]bstacle_class'], stderr=subprocess.DEVNULL)

    # 5. Publish vehicle:0.92 at 3 Hz
    pub_veh = subprocess.Popen(
        ['ros2', 'topic', 'pub', '-r', '3', '/obstacle_class', 'std_msgs/msg/String', "{data: 'vehicle:0.92'}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
    )
    wait_for_class_in_state('vehicle')
    print(f'[5. Pub "vehicle:0.92" @ 3Hz]  state="{node.latest_state_str}", cmd_lin={node.latest_cmd_lin:.3f} m/s')

    # 6. Fault injection: kill /obstacle_class publisher completely and run for 15s to verify 0 collisions
    try:
        os.killpg(os.getpgid(pub_veh.pid), signal.SIGTERM)
    except Exception:
        pass
    subprocess.run(['pkill', '-9', '-f', '[o]bstacle_class'], stderr=subprocess.DEVNULL)
    spin_wait(15.0)
    print(
        f'[6. Fault test: /obstacle_class killed for 15s] collisions={node.collision_count}, '
        f'min_lidar_raw={node.min_lidar_raw:.3f}m (min_edge={node.min_edge_clearance:.3f}m), '
        f'distance_traveled={node.total_distance:.2f}m, state="{node.latest_state_str}"'
    )

    node.destroy_node()
    try:
        os.killpg(os.getpgid(sim_proc.pid), signal.SIGTERM)
    except Exception:
        pass
    kill_sim_processes()


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Step 2 avoid_obstacle verification suite')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 7, 42])
    parser.add_argument('--duration', type=float, default=180.0, help='Sim time duration per seed (s)')
    parser.add_argument('--rtf', type=float, default=2.5, help='Gazebo RTF during headless batch test')
    parser.add_argument('--collision-thresh', type=float, default=0.175, help='Collision threshold from LiDAR center (m)')
    parser.add_argument('--skip-seeds', action='store_true')
    parser.add_argument('--skip-cnn', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    try:
        if not args.skip_cnn:
            run_cnn_and_fault_tests()

        if not args.skip_seeds:
            print('\n======================================================================')
            print(f'TEST 1-3: MULTI-SEED BENCHMARK (seeds={args.seeds}, sim_duration={args.duration}s)')
            print('======================================================================')
            results = []
            for s in args.seeds:
                res = run_seed_trial(s, args.duration, args.rtf, args.collision_thresh)
                results.append(res)
                print(
                    f"Seed {res['seed']:2d} | sim_t={res['sim_duration_s']:6.1f}s | "
                    f"collisions={res['collisions']} | "
                    f"min_raw={res['min_lidar_raw_m']:.3f}m (min_edge={res['min_edge_clearance_m']:.3f}m) | "
                    f"dist={res['total_distance_m']:5.2f}m | "
                    f"cells(0.5m): exact={res['exact_cells']} ({res['exact_area_m2']:.2f}m^2), "
                    f"swept={res['swept_cells']} ({res['swept_pct']}%), "
                    f"corridor={res['corridor_cells']} ({res['corridor_pct']}%) | "
                    f"RECOVER={res['recover_entries']} | max_stuck={res['max_stuck_sec']:.2f}s",
                    flush=True,
                )

            all_pass = all(r['collisions'] == 0 and r['max_stuck_sec'] < 15.0 for r in results)
            print('----------------------------------------------------------------------')
            print(f'OVERALL MULTI-SEED VERDICT: {"PASS (0 collisions, 0 stuck > 15s)" if all_pass else "FAIL"}')
            print('======================================================================')
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
