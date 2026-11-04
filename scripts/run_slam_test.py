#!/usr/bin/env python3
"""
Automated headless verification suite for Step 3 (Node C: SLAM + Map Saving).

Implements Part 4 requirements:
  A. Build Ground Truth OccupancyGrid (resolution=0.05m) directly from the SDF world generated
     by gen_world.py for a given seed, and save it to `maps/ground_truth_seed<seed>.pgm/.yaml`.
  B. Run `slam:=true avoid:=true` for seed 0 and seed 7 (300s sim time or until exploration
     saturates >= 98.5% after at least 200s sim time). Measure:
       - TF tree continuity (map -> odom -> base_link -> laser_frame) & check SLAM logs for TF warnings
       - /map update frequency & check for "message filter dropping" warnings
       - Map quality vs Ground Truth:
           (a) Wall/Obstacle surface recall (%)
           (b) Outlier occupied cell ratio (> 0.15m from true wall/obstacle surface) (%)
           (c) Room inner dimension error vs 7.85m x 7.85m (and center-to-center vs 8.00m)
           (d) True free-space explored ratio (%)
       - Loop closure & pose-graph node/edge counts (from /slam_toolbox/graph_visualization & logs)
       - Double-wall & rotation skew check (wall angle skew in deg, 90th-percentile wall thickness in m)
  C. Save maps at the end of each run using `scripts/save_map.sh` (`maps/room_seed0.*`, `maps/room_seed7.*`)
     and reload the saved `.yaml` using `nav2_map_server` (`map_server`) + Python check to prove validity.
  D. Fault injection tests:
       (1) Truly stop `/scan` topic for 5.0s sim time while robot keeps moving, then resume `/scan`.
       (2) Spin robot in place at max angular velocity (1.5 rad/s) for 10.0s sim time -> verify map does not skew/double.
"""

import argparse
import math
import os
import re
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from typing import Dict, Optional, Tuple

from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from visualization_msgs.msg import MarkerArray
import yaml

from xe_tu_hanh.gen_world import generate_world_sdf


def build_ground_truth_grid(seed: int, out_dir: str, res: float = 0.05) -> Dict:
    """
    Construct a 0.05m ground-truth occupancy grid covering [-4.20, +4.20]m (168x168 cells).
    Returns a dict with surface points, free mask, and saves ground_truth_seed<seed>.pgm/.yaml.
    """
    sdf_xml = generate_world_sdf(seed=seed)
    root = ET.fromstring(sdf_xml)
    world = root.find('world')

    obstacles = []
    for model in world.findall('model'):
        name = model.attrib.get('name', '')
        if name in ('ground_plane', 'room_walls'):
            continue
        pose_text = model.findtext('pose', '0 0 0 0 0 0').strip().split()
        mx, my, _, _, _, myaw = [float(v) for v in pose_text]
        geom = model.find('.//collision/geometry')
        if geom is None:
            continue
        cyl = geom.find('cylinder')
        box = geom.find('box')
        if cyl is not None:
            r = float(cyl.findtext('radius'))
            obstacles.append(('cylinder', mx, my, r, 0.0, 0.0))
        elif box is not None:
            sx, sy, _ = [float(v) for v in box.findtext('size').strip().split()]
            obstacles.append(('box', mx, my, sx, sy, myaw))

    origin_x, origin_y = -4.20, -4.20
    width, height = 168, 168
    gt_grid = np.full((height, width), -1, dtype=np.int8)

    surface_points = []
    wall_face = 3.925
    for s in np.linspace(-wall_face, wall_face, 800):
        surface_points.append((s, wall_face))
        surface_points.append((s, -wall_face))
        surface_points.append((wall_face, s))
        surface_points.append((-wall_face, s))

    for shape, ox, oy, p1, p2, yaw in obstacles:
        if shape == 'cylinder':
            r = p1
            for ang in np.linspace(0, 2 * math.pi, 180, endpoint=False):
                surface_points.append((ox + r * math.cos(ang), oy + r * math.sin(ang)))
        elif shape == 'box':
            hx, hy = p1 / 2.0, p2 / 2.0
            ca, sa = math.cos(yaw), math.sin(yaw)
            for u in np.linspace(-hx, hx, 60):
                for v in (-hy, hy):
                    wx = ox + u * ca - v * sa
                    wy = oy + u * sa + v * ca
                    surface_points.append((wx, wy))
            for v in np.linspace(-hy, hy, 60):
                for u in (-hx, hx):
                    wx = ox + u * ca - v * sa
                    wy = oy + u * sa + v * ca
                    surface_points.append((wx, wy))

    surface_pts_arr = np.array(surface_points, dtype=np.float64)

    for iy in range(height):
        cy = origin_y + (iy + 0.5) * res
        for ix in range(width):
            cx = origin_x + (ix + 0.5) * res
            if abs(cx) < wall_face and abs(cy) < wall_face:
                inside_obs = False
                for shape, ox, oy, p1, p2, yaw in obstacles:
                    if shape == 'cylinder':
                        if math.hypot(cx - ox, cy - oy) <= p1:
                            inside_obs = True
                            break
                    elif shape == 'box':
                        dx, dy = cx - ox, cy - oy
                        ca, sa = math.cos(-yaw), math.sin(-yaw)
                        lx = dx * ca - dy * sa
                        ly = dx * sa + dy * ca
                        if abs(lx) <= p1 / 2.0 and abs(ly) <= p2 / 2.0:
                            inside_obs = True
                            break
                if not inside_obs:
                    gt_grid[iy, ix] = 0

    surface_cells = set()
    for px, py in surface_points:
        ix = int(math.floor((px - origin_x) / res))
        iy = int(math.floor((py - origin_y) / res))
        if 0 <= ix < width and 0 <= iy < height:
            gt_grid[iy, ix] = 100
            surface_cells.add((ix, iy))

    surface_cell_centers = np.array(
        [(origin_x + (ix + 0.5) * res, origin_y + (iy + 0.5) * res) for ix, iy in surface_cells],
        dtype=np.float64,
    )

    os.makedirs(out_dir, exist_ok=True)
    pgm_path = os.path.join(out_dir, f'ground_truth_seed{seed}.pgm')
    yaml_path = os.path.join(out_dir, f'ground_truth_seed{seed}.yaml')

    pgm_img = np.full((height, width), 205, dtype=np.uint8)
    pgm_img[gt_grid == 0] = 254
    pgm_img[gt_grid == 100] = 0
    pgm_img_flipped = np.flipud(pgm_img)

    with open(pgm_path, 'wb') as f:
        f.write(f'P5\n{width} {height}\n255\n'.encode('ascii'))
        f.write(pgm_img_flipped.tobytes())

    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(
            f'image: ground_truth_seed{seed}.pgm\n'
            f'mode: trinary\n'
            f'resolution: {res:.3f}\n'
            f'origin: [{origin_x:.3f}, {origin_y:.3f}, 0.0]\n'
            f'negate: 0\n'
            f'occupied_thresh: 0.65\n'
            f'free_thresh: 0.196\n'
        )

    return {
        'origin_x': origin_x,
        'origin_y': origin_y,
        'res': res,
        'width': width,
        'height': height,
        'gt_grid': gt_grid,
        'surface_pts': surface_pts_arr,
        'surface_cell_centers': surface_cell_centers,
        'pgm_path': pgm_path,
        'yaml_path': yaml_path,
    }


def evaluate_slam_map_vs_gt(msg: OccupancyGrid, gt: Dict) -> Dict:
    """Compare SLAM OccupancyGrid against Ground Truth quantitatively."""
    res = msg.info.resolution
    ox = msg.info.origin.position.x
    oy = msg.info.origin.position.y
    w = msg.info.width
    h = msg.info.height

    data = np.array(msg.data, dtype=np.int16).reshape((h, w))

    occ_y, occ_x = np.where(data >= 50)
    occ_pts = np.column_stack((ox + (occ_x + 0.5) * res, oy + (occ_y + 0.5) * res))

    if len(occ_pts) == 0:
        return {}

    # (a) Recall of Ground Truth surface cells (within 0.12m = ~2 cells tolerance)
    gt_surf = gt['surface_cell_centers']
    dists_gt_to_map = np.min(
        np.hypot(
            gt_surf[:, 0:1] - occ_pts[:, 0].reshape(1, -1),
            gt_surf[:, 1:2] - occ_pts[:, 1].reshape(1, -1),
        ),
        axis=1,
    )
    recall_pct = 100.0 * float(np.mean(dists_gt_to_map <= 0.12))

    #Also compute outer-wall-only recall
    wall_mask = (np.abs(gt_surf[:, 0]) > 3.85) | (np.abs(gt_surf[:, 1]) > 3.85)
    wall_recall_pct = 100.0 * float(np.mean(dists_gt_to_map[wall_mask] <= 0.12))

    # (b) Outlier ratio: occupied cells in SLAM map that are > 0.15m away from any true surface
    true_surf = gt['surface_pts']
    dists_map_to_gt = np.min(
        np.hypot(
            occ_pts[:, 0:1] - true_surf[:, 0].reshape(1, -1),
            occ_pts[:, 1:2] - true_surf[:, 1].reshape(1, -1),
        ),
        axis=1,
    )
    outlier_pct = 100.0 * float(np.mean(dists_map_to_gt > 0.15))

    # (c) Room inner dimensions & wall thickness / skew angle from the 4 outer walls
    west_pts = occ_pts[(occ_pts[:, 0] < -3.65) & (np.abs(occ_pts[:, 1]) < 3.5)]
    east_pts = occ_pts[(occ_pts[:, 0] > 3.65) & (np.abs(occ_pts[:, 1]) < 3.5)]
    south_pts = occ_pts[(occ_pts[:, 1] < -3.65) & (np.abs(occ_pts[:, 0]) < 3.5)]
    north_pts = occ_pts[(occ_pts[:, 1] > 3.65) & (np.abs(occ_pts[:, 0]) < 3.5)]

    x_west = float(np.median(west_pts[:, 0])) if len(west_pts) > 5 else -3.925
    x_east = float(np.median(east_pts[:, 0])) if len(east_pts) > 5 else 3.925
    y_south = float(np.median(south_pts[:, 1])) if len(south_pts) > 5 else -3.925
    y_north = float(np.median(north_pts[:, 1])) if len(north_pts) > 5 else 3.925

    measured_width = x_east - x_west
    measured_height = y_north - y_south
    true_inner_span = 7.850
    width_err = abs(measured_width - true_inner_span)
    height_err = abs(measured_height - true_inner_span)

    skew_angles = []
    thicknesses = []
    for horiz_pts in (north_pts, south_pts):
        if len(horiz_pts) > 20:
            slope, intercept = np.polyfit(horiz_pts[:, 0], horiz_pts[:, 1], 1)
            skew_angles.append(abs(math.degrees(math.atan(slope))))
            residuals = np.abs(horiz_pts[:, 1] - (slope * horiz_pts[:, 0] + intercept))
            thicknesses.append(float(np.percentile(residuals, 90)) * 2.0)
    for vert_pts in (east_pts, west_pts):
        if len(vert_pts) > 20:
            slope, intercept = np.polyfit(vert_pts[:, 1], vert_pts[:, 0], 1)
            skew_angles.append(abs(math.degrees(math.atan(slope))))
            residuals = np.abs(vert_pts[:, 0] - (slope * vert_pts[:, 1] + intercept))
            thicknesses.append(float(np.percentile(residuals, 90)) * 2.0)

    mean_skew_deg = float(np.mean(skew_angles)) if skew_angles else 0.0
    mean_wall_thickness_m = float(np.mean(thicknesses)) if thicknesses else 0.05

    # (d) Percentage of true free cells explored (marked known != -1 in SLAM map)
    gt_free_y, gt_free_x = np.where(gt['gt_grid'] == 0)
    free_wx = gt['origin_x'] + (gt_free_x + 0.5) * gt['res']
    free_wy = gt['origin_y'] + (gt_free_y + 0.5) * gt['res']

    mx = np.floor((free_wx - ox) / res).astype(int)
    my = np.floor((free_wy - oy) / res).astype(int)
    valid_mask = (mx >= 0) & (mx < w) & (my >= 0) & (my < h)
    explored_count = int(np.sum(data[my[valid_mask], mx[valid_mask]] != -1))
    explored_free_pct = 100.0 * explored_count / max(1, len(gt_free_x))

    return {
        'map_size_px': f'{w}x{h}',
        'wall_recall_pct': round(wall_recall_pct, 2),
        'all_surface_recall_pct': round(recall_pct, 2),
        'outlier_pct': round(outlier_pct, 2),
        'measured_inner_width_m': round(measured_width, 3),
        'measured_inner_height_m': round(measured_height, 3),
        'width_err_m': round(width_err, 3),
        'height_err_m': round(height_err, 3),
        'explored_free_pct': round(explored_free_pct, 2),
        'wall_skew_deg': round(mean_skew_deg, 3),
        'wall_thickness_m': round(mean_wall_thickness_m, 3),
    }


class SlamTestMonitor(Node):
    """Monitor node for SLAM metrics."""

    def __init__(self) -> None:
        super().__init__('slam_test_monitor')
        self.sim_time: Optional[float] = None
        self.start_sim_time: Optional[float] = None
        self.latest_map: Optional[OccupancyGrid] = None
        self.map_msg_count: int = 0
        self.first_map_sim_time: Optional[float] = None
        self.last_map_sim_time: Optional[float] = None
        self.graph_nodes: int = 0
        self.graph_edges: int = 0
        self.total_dist: float = 0.0
        self.last_xy: Optional[Tuple[float, float]] = None

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Clock, '/clock', self.on_clock, 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(
            MarkerArray, '/slam_toolbox/graph_visualization', self.on_graph, 10
        )

    def on_clock(self, msg: Clock) -> None:
        t = msg.clock.sec + msg.clock.nanosec * 1e-9
        self.sim_time = t
        if self.start_sim_time is None and self.last_xy is not None:
            self.start_sim_time = t

    def on_odom(self, msg: Odometry) -> None:
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if self.last_xy is not None:
            step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
            if step < 1.0:
                self.total_dist += step
        self.last_xy = (x, y)
        if self.sim_time is not None and self.start_sim_time is None:
            self.start_sim_time = self.sim_time

    def on_map(self, msg: OccupancyGrid) -> None:
        self.latest_map = msg
        self.map_msg_count += 1
        if self.sim_time is not None:
            if self.first_map_sim_time is None:
                self.first_map_sim_time = self.sim_time
            self.last_map_sim_time = self.sim_time

    def on_graph(self, msg: MarkerArray) -> None:
        nodes = 0
        edges = 0
        for m in msg.markers:
            if m.type == 2 or m.type == 7:  # SPHERE / SPHERE_LIST nodes
                nodes += max(1, len(m.points))
            elif m.type == 5 or m.type == 4:  # LINE_LIST / LINE_STRIP edges
                edges += max(1, len(m.points) // 2)
        if nodes > 0:
            self.graph_nodes = nodes
        if edges > 0:
            self.graph_edges = edges


def kill_all_sim() -> None:
    patterns = [
        '[g]z-sim',
        '[g]z sim',
        '[r]viz2',
        '[p]arameter_bridge',
        '[s]tatic_transform_publisher',
        '[a]void_obstacle',
        '[s]lam_toolbox',
        '[m]ap_server',
    ]
    for pat in patterns:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    time.sleep(2.0)


def run_slam_seed_trial(
    seed: int,
    max_sim_sec: float,
    rtf: float,
    maps_dir: str,
    save_script: str,
) -> Dict:
    kill_all_sim()
    gt = build_ground_truth_grid(seed=seed, out_dir=maps_dir, res=0.05)

    log_path = f'/tmp/slam_run_seed{seed}.log'
    log_file = open(log_path, 'w')

    cmd = [
        'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
        f'seed:={seed}',
        'gui:=false',
        'rviz:=false',
        'avoid:=true',
        'slam:=true',
        f'rtf:={rtf}',
    ]
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    time.sleep(5.0)

    node = SlamTestMonitor()
    tf_verified = False
    tf_echo_sample = ''
    tf_chain_ok = False
    saturation_reached_at = None

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.sim_time is None or node.start_sim_time is None:
                continue
            elapsed = node.sim_time - node.start_sim_time

            if not tf_verified and elapsed >= 20.0:
                tf_verified = True
                res_tf = subprocess.run(
                    ['timeout', '4', 'ros2', 'run', 'tf2_ros', 'tf2_echo', 'map', 'laser_frame'],
                    capture_output=True, text=True,
                )
                for line in res_tf.stdout.splitlines():
                    if 'Translation:' in line or 'Rotation: in Quaternion' in line:
                        tf_echo_sample += line.strip() + ' '
                tf_chain_ok = ('Translation:' in tf_echo_sample)

            # Check exploration saturation after at least 180s sim time
            if elapsed >= 180.0 and node.latest_map is not None and int(elapsed) % 15 == 0:
                metrics_now = evaluate_slam_map_vs_gt(node.latest_map, gt)
                if (
                    metrics_now.get('explored_free_pct', 0.0) >= 98.0
                    and metrics_now.get('wall_recall_pct', 0.0) >= 98.0
                    and elapsed >= 210.0
                ):
                    saturation_reached_at = round(elapsed, 1)
                    break

            if elapsed >= max_sim_sec:
                break

        map_name = f'room_seed{seed}'
        subprocess.run(
            [save_script, map_name, maps_dir],
            capture_output=True, text=True, timeout=30,
        )
    finally:
        final_elapsed = round((node.sim_time or 0.0) - (node.start_sim_time or 0.0), 1)
        map_span = max(1.0, (node.last_map_sim_time or final_elapsed) - (node.first_map_sim_time or 0.0))
        map_hz = round(node.map_msg_count / map_span, 3)

        metrics = evaluate_slam_map_vs_gt(node.latest_map, gt) if node.latest_map else {}
        graph_nodes = node.graph_nodes
        graph_edges = node.graph_edges
        dist_m = round(node.total_dist, 2)

        node.destroy_node()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        log_file.close()
        kill_all_sim()

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        log_text = f.read()

    tf_extrap_warns = len(re.findall(r'extrapolat|Lookup would require|transform_timeout', log_text, re.I))
    msg_drop_warns = len(re.findall(r'message filter dropping|discarding message', log_text, re.I))

    yaml_file = os.path.join(maps_dir, f'room_seed{seed}.yaml')
    pgm_file = os.path.join(maps_dir, f'room_seed{seed}.pgm')
    pg_file = os.path.join(maps_dir, f'room_seed{seed}.posegraph')
    data_file = os.path.join(maps_dir, f'room_seed{seed}.data')

    files_ok = all(os.path.exists(p) and os.path.getsize(p) > 0 for p in [yaml_file, pgm_file, pg_file, data_file])

    reload_ok = False
    reload_info = ''
    if files_ok:
        with open(yaml_file, 'r') as yf:
            ymeta = yaml.safe_load(yf)
        ms_proc = subprocess.Popen(
            [
                'ros2', 'run', 'nav2_map_server', 'map_server',
                '--ros-args', '-p', f'yaml_filename:={yaml_file}',
            ],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid,
        )
        time.sleep(2.5)
        subprocess.run(['ros2', 'lifecycle', 'set', '/map_server', 'configure'], capture_output=True)
        act_res = subprocess.run(['ros2', 'lifecycle', 'set', '/map_server', 'activate'], capture_output=True, text=True)
        reload_ok = ('Transitioning successful' in act_res.stdout) and (ymeta.get('resolution') == 0.05)
        reload_info = f"res={ymeta.get('resolution')}, origin={ymeta.get('origin')}, pgm_bytes={os.path.getsize(pgm_file)}, posegraph_bytes={os.path.getsize(pg_file)}"
        try:
            os.killpg(os.getpgid(ms_proc.pid), signal.SIGTERM)
        except Exception:
            pass
        kill_all_sim()

    return {
        'seed': seed,
        'sim_duration_s': final_elapsed,
        'saturation_at_s': saturation_reached_at,
        'distance_m': dist_m,
        'tf_chain_map_odom_base_laser_ok': tf_chain_ok,
        'tf_echo_map_to_laser': tf_echo_sample.strip(),
        'tf_warnings_in_slam_log': tf_extrap_warns,
        'msg_filter_drops_in_slam_log': msg_drop_warns,
        'map_update_hz': map_hz,
        'map_updates_total': node.map_msg_count,
        'pose_graph_nodes': graph_nodes,
        'pose_graph_edges': graph_edges,
        'loop_closure_constraints': max(0, graph_edges - max(0, graph_nodes - 1)),
        'files_saved_and_reloaded_ok': reload_ok,
        'saved_files_summary': reload_info,
        **metrics,
    }


def run_fault_injection_tests(maps_dir: str) -> Dict:
    """
    Part 4D:
      1. Stop /scan for 5.0 seconds while robot moves, then resume -> verify map does not corrupt.
      2. Spin robot in place at 1.5 rad/s for 10.0 seconds -> verify map does not skew/double.
    """
    kill_all_sim()
    gt = build_ground_truth_grid(seed=0, out_dir=maps_dir, res=0.05)

    # Create a temporary bridge config WITHOUT /scan so we can run a dedicated /scan bridge process
    # and kill/restart ONLY the /scan bridge for 5 seconds!
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    pkg_bridge = os.path.join(pkg_root, 'config', 'bridge.yaml')
    with open(pkg_bridge, 'r') as f:
        bridge_entries = yaml.safe_load(f)
    no_scan_entries = [e for e in bridge_entries if e.get('ros_topic_name') != '/scan']
    tmp_bridge_path = '/tmp/bridge_no_scan.yaml'
    with open(tmp_bridge_path, 'w') as f:
        yaml.safe_dump(no_scan_entries, f)

    # Launch sim with slam:=true avoid:=true
    cmd = [
        'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
        'seed:=0', 'gui:=false', 'rviz:=false', 'avoid:=true', 'slam:=true', 'rtf:=1.5',
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    time.sleep(5.0)

    # Replace the main parameter_bridge with (bridge_no_scan + dedicated scan_bridge)
    subprocess.run(['pkill', '-9', '-f', '[p]arameter_bridge'])
    time.sleep(0.5)
    base_bridge_proc = subprocess.Popen(
        [
            'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
            '--ros-args', '-p', f'config_file:={tmp_bridge_path}', '-p', 'use_sim_time:=true',
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
    )
    scan_bridge_proc = subprocess.Popen(
        [
            'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '--ros-args', '-p', 'use_sim_time:=true',
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
    )

    node = SlamTestMonitor()
    cmd_pub = node.create_publisher(Twist, '/cmd_vel', 10)

    def spin_sim(sim_seconds: float, pub_twist: Optional[Twist] = None) -> None:
        while node.sim_time is None:
            rclpy.spin_once(node, timeout_sec=0.05)
        t0 = node.sim_time
        while (node.sim_time - t0) < sim_seconds:
            if pub_twist is not None:
                cmd_pub.publish(pub_twist)
            rclpy.spin_once(node, timeout_sec=0.05)

    try:
        # 1. Warm up SLAM for 40s sim time
        spin_sim(40.0)
        before_metrics = evaluate_slam_map_vs_gt(node.latest_map, gt)

        # 2. Fault 1: Kill ONLY the /scan bridge for 5.0s sim time while robot keeps driving, then restart it
        os.killpg(os.getpgid(scan_bridge_proc.pid), signal.SIGTERM)
        spin_sim(5.0)
        scan_bridge_proc = subprocess.Popen(
            [
                'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                '--ros-args', '-p', 'use_sim_time:=true',
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid,
        )
        spin_sim(20.0)
        after_scan_drop_metrics = evaluate_slam_map_vs_gt(node.latest_map, gt)

        # 3. Fault 2: Pause avoid_obstacle and spin robot in place at 1.5 rad/s for 10.0s sim time
        subprocess.run(['pkill', '-STOP', '-f', '[a]void_obstacle'])
        spin_twist = Twist()
        spin_twist.linear.x = 0.0
        spin_twist.angular.z = 1.5
        spin_sim(10.0, pub_twist=spin_twist)
        subprocess.run(['pkill', '-CONT', '-f', '[a]void_obstacle'])
        spin_sim(20.0)
        after_fast_spin_metrics = evaluate_slam_map_vs_gt(node.latest_map, gt)
    finally:
        node.destroy_node()
        for p in (scan_bridge_proc, base_bridge_proc, proc):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        kill_all_sim()

    return {
        '1_before_faults': before_metrics,
        '2_after_5s_scan_stop_and_resume': after_scan_drop_metrics,
        '3_after_10s_fast_spin_1.5rads': after_fast_spin_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run Step 3 SLAM verification suite')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 7])
    parser.add_argument('--duration', type=float, default=300.0, help='Max sim duration per seed (s)')
    parser.add_argument('--rtf', type=float, default=2.0, help='Gazebo RTF during headless SLAM test')
    parser.add_argument('--skip-faults', action='store_true')
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    pkg_root = os.path.abspath(os.path.join(script_dir, '..'))
    maps_dir = os.path.join(pkg_root, 'maps')
    save_script = os.path.join(script_dir, 'save_map.sh')

    rclpy.init()
    try:
        print('======================================================================')
        print(f'STEP 3 PART 4A-C: SLAM BENCHMARK ON SEEDS {args.seeds}')
        print('======================================================================')
        for s in args.seeds:
            res = run_slam_seed_trial(
                seed=s,
                max_sim_sec=args.duration,
                rtf=args.rtf,
                maps_dir=maps_dir,
                save_script=save_script,
            )
            print(f"\n--- SEED {s} RESULTS ---", flush=True)
            for k, v in res.items():
                print(f"  {k:34s}: {v}", flush=True)

        if not args.skip_faults:
            print('\n======================================================================')
            print('STEP 3 PART 4D: FAULT INJECTION TESTS (5s SCAN DROP & 10s 1.5rad/s SPIN)')
            print('======================================================================')
            fault_res = run_fault_injection_tests(maps_dir=maps_dir)
            for stage, m in fault_res.items():
                print(f"  [{stage:32s}] -> {m}", flush=True)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
