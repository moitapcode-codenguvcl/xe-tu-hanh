#!/usr/bin/env python3
"""Quick go-to-goal test: launch the maze headless, stop as soon as the car reports /goal_reached.

Usage (inside WSL, after sourcing ROS + workspace):
  python3 scripts/run_goal_test.py --seed 0 --obstacles 0
  python3 scripts/run_goal_test.py --seed 7 --obstacles 4 --obstacle-seed 3 --cnn
Prints one JSON line: goal_reached, wall time, travelled / optimal length (from the node's log), min lidar range.
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_msgs.msg import TFMessage

PATTERNS = ['[g]z-sim', '[g]z sim', '[r]viz2', '[p]arameter_bridge', '[s]tatic_transform_publisher',
            '[a]void_obstacle', '[c]lassify_obstacle', '[c]ontrol_panel', '[g]oal_manager',
            '[s]lam_toolbox', '[m]ap_server']


def kill_all_sim() -> None:
    for pat in PATTERNS:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    time.sleep(2.0)


class Monitor(Node):
    def __init__(self) -> None:
        super().__init__('goal_test_monitor')
        self.reached = False
        self.min_range = 99.0
        tl = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                        reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Bool, '/goal_reached', self._on_reached, tl)
        self.create_subscription(LaserScan, '/scan', self._on_scan, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(TFMessage, '/world/dynamic_pose', self._on_dyn_pose, 10)
        self.pub_goal_pose = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.pub_ctrl = self.create_publisher(String, '/control_cmd', 10)
        self.odom_xy = (0.0, 0.0)
        self.world_xy = None
        self.max_abs_world = 0.0
        self.trace = []  # (odom_x, odom_y) sampled every ~2 s wall time
        self._last_trace = 0.0

    def _on_dyn_pose(self, msg: TFMessage) -> None:
        if msg.transforms:
            tr = msg.transforms[0].transform
            wx, wy = float(tr.translation.x), float(tr.translation.y)
            self.world_xy = (wx, wy)
            self.max_abs_world = max(self.max_abs_world, abs(wx), abs(wy))

    def _on_odom(self, msg: Odometry) -> None:
        self.odom_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if time.time() - self._last_trace > 2.0:
            self._last_trace = time.time()
            self.trace.append(self.odom_xy)

    def _on_reached(self, msg: Bool) -> None:
        self.reached = bool(msg.data)

    def _on_scan(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if msg.range_min < r < msg.range_max]
        if vals:
            self.min_range = min(self.min_range, min(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--start-cell', default='0,0')
    ap.add_argument('--goal-cell', default='5,5')
    ap.add_argument('--dynamic-goal-cell', default='',
                    help='optional second goal cell sent via /goal_pose after reaching --goal-cell')
    ap.add_argument('--reset-before-dynamic', action='store_true',
                    help='teleport robot back to start_pose before sending --dynamic-goal-cell')
    ap.add_argument('--obstacles', type=int, default=0)
    ap.add_argument('--obstacle-seed', type=int, default=3)
    ap.add_argument('--cnn', action='store_true')
    ap.add_argument('--no-slam', action='store_true',
                    help='odometry-only localisation (drifts over long runs; SLAM is the default)')
    ap.add_argument('--trace', action='store_true', help='print the sequence of maze cells visited')
    ap.add_argument('--rtf', type=float, default=1.0)
    ap.add_argument('--timeout', type=float, default=150.0, help='wall-clock seconds')
    a = ap.parse_args()

    kill_all_sim()
    log_path = os.path.join(tempfile.gettempdir(), 'goal_test_launch.log')
    cmd = ['ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py', 'layout:=maze', f'seed:={a.seed}',
           f'start_cell:={a.start_cell}', f'goal_cell:={a.goal_cell}', f'obstacles:={a.obstacles}',
           f'obstacle_seed:={a.obstacle_seed}', 'gui:=false', 'rviz:=false', 'avoid:=true',
           f'cnn:={"true" if a.cnn else "false"}', f'slam:={"false" if a.no_slam else "true"}', f'rtf:={a.rtf}']
    rclpy.init()
    mon = Monitor()
    t0 = time.time()
    second_goal_sent = False
    first_leg_reached = False
    with open(log_path, 'w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
        try:
            while time.time() - t0 < a.timeout:
                rclpy.spin_once(mon, timeout_sec=0.2)
                if mon.reached:
                    if a.dynamic_goal_cell and not second_goal_sent:
                        first_leg_reached = True
                        second_goal_sent = True
                        info_path = os.path.join(
                            os.environ.get('AMENT_PREFIX_PATH', '').split(':')[0],
                            'share', 'xe_tu_hanh', 'maps', 'current_scenario_info.json',
                        )
                        info = json.load(open(info_path))
                        cells = {f"{c['r']},{c['c']}": (c['x'], c['y']) for c in info['cells']}
                        if a.reset_before_dynamic:
                            sp = info.get('start_pose') or info.get('start') or {}
                            sx, sy, syaw = float(sp.get('x', -3.5)), float(sp.get('y', -3.5)), float(sp.get('yaw', 0.0))
                            subprocess.run(
                                ['gz', 'service', '-s', '/world/room_world/set_pose_vector',
                                 '--reqtype', 'gz.msgs.Pose_V', '--reptype', 'gz.msgs.Boolean',
                                 '--timeout', '1000', '--req',
                                 f'pose: {{name: "xe_tu_hanh", position: {{x: {sx}, y: {sy}, z: 0.033}}, '
                                 f'orientation: {{z: {math.sin(syaw*0.5)}, w: {math.cos(syaw*0.5)}}}}}'],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            )
                            mon.pub_ctrl.publish(
                                String(data=json.dumps({'action': 'set_start', 'x': sx, 'y': sy, 'yaw': syaw}))
                            )
                            time.sleep(0.4)
                        gx, gy = cells[a.dynamic_goal_cell]
                        msg = PoseStamped()
                        msg.header.frame_id = 'world'
                        msg.pose.position.x = float(gx)
                        msg.pose.position.y = float(gy)
                        msg.pose.orientation.w = 1.0
                        mon.reached = False
                        time.sleep(0.5)
                        mon.pub_goal_pose.publish(msg)
                    else:
                        break
        finally:
            time.sleep(1.5)  # let the node's final [GOAL_REACHED] log line reach the file
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            time.sleep(1.0)
            kill_all_sim()
    wall = time.time() - t0
    text = open(log_path, errors='ignore').read()
    matches = re.findall(
        r'\[GOAL_REACHED\] t=([\d.]+)s travelled=([\d.]+)m optimal=([\d.]+|None)m efficiency=([\w.]+)',
        text,
    )
    result = {'seed': a.seed, 'obstacles': a.obstacles, 'goal_reached': mon.reached,
              'wall_sec': round(wall, 1), 'min_lidar_range_m': round(mon.min_range, 3),
              'max_abs_world_m': round(mon.max_abs_world, 3)}
    if a.dynamic_goal_cell:
        result['first_leg_reached'] = first_leg_reached
        result['goals_reached_count'] = len(matches)
    if matches:
        m = matches[-1]
        result.update(sim_sec=float(m[0]), travelled_m=float(m[1]),
                      optimal_m=m[2], efficiency=m[3])
    print(json.dumps(result))
    if a.trace:  # sequence of maze cells visited (odom origin = start pose)
        info_path = os.path.join(os.environ.get('AMENT_PREFIX_PATH', '').split(':')[0], 'share',
                                 'xe_tu_hanh', 'maps', 'current_scenario_info.json')
        info = json.load(open(info_path))
        sx, sy, syaw = info['start_pose']['x'], info['start_pose']['y'], info['start_pose']['yaw']
        cells = {f"{c['r']},{c['c']}": (c['x'], c['y']) for c in info['cells']}
        seq = []
        for ox, oy in mon.trace:
            wx = sx + ox * math.cos(syaw) - oy * math.sin(syaw)
            wy = sy + ox * math.sin(syaw) + oy * math.cos(syaw)
            k = min(cells, key=lambda c: math.hypot(wx - cells[c][0], wy - cells[c][1]))
            if not seq or seq[-1] != k:
                seq.append(k)
        print('cells visited:', ' '.join(seq))
    mon.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
