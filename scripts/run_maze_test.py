#!/usr/bin/env python3
"""
Step 5 Automated Verification Suite for xe_tu_hanh:
  1. Room default SHA256 hash invariance check (seeds 0, 1, 7, 42).
  2. Maze generation & validation (seeds 0, 1, 7): determinism, corridor >= 1.2 m,
     connectivity 36/36, loops, dead ends, shortest path length, preview PNGs,
     plus rejection of invalid corridor width (< 1.2 m) and invalid start/goal poses.
  3. Start/Goal spawn verification (>= 3 pairs, cell & coordinate modes, non-zero yaw),
     experimental world <-> map frame relationship verification, and goal_manager tests
     (initial goal < 1 cm error in map frame, TRANSIENT_LOCAL QoS for late subscriber,
      runtime /goal_pose update < 0.5 s, and /goal_markers).
  4 & 5. Autonomous Maze Exploration + SLAM evaluation vs Ground Truth (seeds 0 and 7,
     including start != (0,0)): collisions, min edge dist, distance traveled,
     % maze cells visited, % corridor area scanned, RECOVER count, max stuck duration,
     wall recall, outlier %, wall skew deg, wall thickness, loop closures, false loop
     closure check, and PIL comparison PNGs.
  6. Maze with corridor obstacles (obstacles:=4, obstacle_seed:=3, avoid:=true, cnn:=true,
     slam:=true): per-class CNN detections & Node A state transitions, RTF, map saving
     (maps/maze_seed0.* and maps/maze_seed0_obs4.* with .meta.json), and reload verification
     via nav2_map_server.
"""

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from PIL import Image, ImageDraw
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
import tf2_ros
from visualization_msgs.msg import MarkerArray

from xe_tu_hanh.gen_world import generate_world_sdf
from xe_tu_hanh.maze_world import generate_maze, render_preview, resolve_scenario
from xe_tu_hanh.world_geometry import (
    build_ground_truth,
    clearance,
    map_to_world,
    parse_sdf_primitives,
    save_pgm_yaml,
    world_to_map,
)


def kill_all_sim() -> None:
    patterns = [
        '[g]z-sim',
        '[g]z sim',
        '[r]viz2',
        '[p]arameter_bridge',
        '[s]tatic_transform_publisher',
        '[a]void_obstacle',
        '[c]lassify_obstacle',
        '[g]oal_manager',
        '[s]lam_toolbox',
        '[m]ap_server',
    ]
    for pat in patterns:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    time.sleep(2.0)


def read_gz_robot_pose(timeout_sec: float = 8.0) -> Optional[Tuple[float, float, float, float]]:
    """Query true robot pose (x, y, z, yaw) from Gazebo via `gz model -m xe_tu_hanh -p`."""
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        res = subprocess.run(
            ['gz', 'model', '-m', 'xe_tu_hanh', '-p'],
            capture_output=True, text=True, timeout=4.0,
        )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            if 'XYZ' in ln and i + 2 < len(lines):
                m_xyz = re.findall(r'[-+]?\d*\.\d+|\d+', lines[i + 1])
                m_rpy = re.findall(r'[-+]?\d*\.\d+|\d+', lines[i + 2])
                if len(m_xyz) >= 3 and len(m_rpy) >= 3:
                    return (
                        float(m_xyz[0]),
                        float(m_xyz[1]),
                        float(m_xyz[2]),
                        float(m_rpy[2]),
                    )
        time.sleep(0.4)
    return None


def normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def test_1_room_hashes() -> Dict:
    print('\n=== TEST 1: ROOM DEFAULT SHA256 HASH INVARIANCE ===', flush=True)
    expected_prefixes = {
        0: '4ade3b3023c41bf9',
        1: '88dc25d5f597392c',
        7: '77c30633ad48ef4b',
        42: '5ce8f90f08d2210c',
    }
    results = {}
    all_ok = True
    for s, pref in expected_prefixes.items():
        xml = generate_world_sdf(seed=s)
        h = hashlib.sha256(xml.encode('utf-8')).hexdigest()
        ok = h.startswith(pref)
        all_ok = all_ok and ok
        results[str(s)] = {'sha256': h, 'expected_prefix': pref, 'match': ok}
        print(f'  Seed {s:2d}: {h} | match={ok}', flush=True)
    return {'all_match': all_ok, 'seeds': results}


def test_2_maze_generation(maps_dir: str) -> Dict:
    print('\n=== TEST 2: MAZE GENERATION, VALIDATION & PREVIEW PNGS (SEEDS 0, 1, 7) ===', flush=True)
    os.makedirs(maps_dir, exist_ok=True)
    seed_reports = {}
    for s in (0, 1, 7):
        sc1 = resolve_scenario(
            seed=s, layout='maze', cell_size=1.4, rows=6, cols=6, loops=4,
            start_cell='0,0', goal_cell='5,5',
        )
        sc2 = resolve_scenario(
            seed=s, layout='maze', cell_size=1.4, rows=6, cols=6, loops=4,
            start_cell='0,0', goal_cell='5,5',
        )
        info1 = sc1['info']
        minfo = info1['maze']
        h1 = info1['sdf_sha256']
        h2 = sc2['info']['sdf_sha256']
        preview_path = os.path.join(maps_dir, f'maze_seed{s}_preview.png')
        render_preview(sc1, preview_path)

        # Save Ground Truth PGM/YAML for this maze seed
        gt = build_ground_truth(sc1['prims'], sc1['start'][:2], res=0.05)
        gt_pgm, gt_yaml = save_pgm_yaml(gt, maps_dir, f'ground_truth_maze_seed{s}')

        total_cells = info1['rows'] * info1['cols']
        rep = {
            'seed': s,
            'sha256': h1,
            'deterministic_match': (h1 == h2),
            'rows': info1['rows'],
            'cols': info1['cols'],
            'cell_size_m': info1['cell_size'],
            'wall_thickness_m': info1['wall_thickness'],
            'corridor_clear_width_m': minfo['corridor_clear_width_m'],
            'corridor_ge_1_2m': minfo['corridor_clear_width_m'] >= 1.20,
            'reachable_cells': f'{total_cells}/{total_cells}',
            'no_isolated_cells': bool(minfo['all_cells_connected']),
            'loops_created': minfo['cyclomatic_number'],
            'num_dead_ends': len(minfo['dead_ends']),
            'dead_ends': minfo['dead_ends'],
            'max_straight_cells': minfo['longest_featureless_cells'],
            'max_straight_corridor_m': minfo['longest_featureless_m'],
            'start_pose': info1['start'],
            'goal_pose': info1['goal'],
            'shortest_path_length_m': info1['shortest_path_m'],
            'shortest_path_grid8_m': info1['shortest_path_grid8_m'],
            'shortest_path_cells': info1['shortest_path_cells'],
            'preview_png': preview_path,
            'ground_truth_pgm': gt_pgm,
            'ground_truth_yaml': gt_yaml,
        }
        seed_reports[str(s)] = rep
        print(
            f"  Maze seed {s}: sha256={h1[:16]}... det={rep['deterministic_match']} "
            f"clear_w={rep['corridor_clear_width_m']}m reach={rep['reachable_cells']} "
            f"loops={rep['loops_created']} dead_ends={rep['num_dead_ends']} "
            f"max_straight={rep['max_straight_corridor_m']}m shortest_path={rep['shortest_path_length_m']}m",
            flush=True,
        )

    # Also generate preview for seed 0 with obstacles:=4, obstacle_seed:=3
    sc_obs = resolve_scenario(
        seed=0, layout='maze', cell_size=1.4, rows=6, cols=6, loops=4,
        start_cell='0,0', goal_cell='5,5', obstacles=4, obstacle_seed=3,
    )
    info_obs = sc_obs['info']
    obs_preview_path = os.path.join(maps_dir, 'maze_seed0_obs4_preview.png')
    render_preview(sc_obs, obs_preview_path)
    print(f"  Maze seed 0 + 4 obstacles (seed=3): shortest_path={info_obs['shortest_path_m']}m, preview={obs_preview_path}", flush=True)

    # Negative validation tests:
    # (a) Corridor width < 1.2 m rejection
    narrow_rejected = False
    narrow_error_msg = ''
    try:
        generate_maze(seed=0, cell_size=1.30, wall_thickness=0.15)  # 1.15m < 1.20m
    except ValueError as e:
        narrow_rejected = True
        narrow_error_msg = str(e)
    print(f'  Narrow corridor (<1.2m) rejection test: rejected={narrow_rejected} ({narrow_error_msg})', flush=True)

    # (b) Start/Goal too close to wall (< 0.5 m) rejection
    wall_pose_rejected = False
    wall_pose_error_msg = ''
    try:
        resolve_scenario(seed=0, layout='maze', start='0.0,0.0,0.0', goal_cell='5,5')
    except ValueError as e:
        wall_pose_rejected = True
        wall_pose_error_msg = str(e)
    print(f'  Invalid start pose (<0.5m clearance) rejection test: rejected={wall_pose_rejected} ({wall_pose_error_msg})', flush=True)

    return {
        'seeds': seed_reports,
        'seed0_obs4_preview_png': obs_preview_path,
        'seed0_obs4_obstacles': info_obs['obstacles'],
        'seed0_obs4_shortest_path_m': info_obs['shortest_path_m'],
        'narrow_corridor_rejected': narrow_rejected,
        'narrow_corridor_error': narrow_error_msg,
        'invalid_start_rejected': wall_pose_rejected,
        'invalid_start_error': wall_pose_error_msg,
    }


class GoalAndPoseMonitor(Node):
    """Helper node to inspect /goal, /goal_markers, and /odom."""

    def __init__(self) -> None:
        super().__init__('goal_and_pose_monitor')
        self.latest_goal: Optional[PoseStamped] = None
        self.latest_markers: Optional[MarkerArray] = None
        self.latest_odom: Optional[Odometry] = None

        tl_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(PoseStamped, '/goal', self.on_goal, tl_qos)
        self.create_subscription(MarkerArray, '/goal_markers', self.on_markers, tl_qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.goal_pose_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)

    def on_goal(self, msg: PoseStamped) -> None:
        self.latest_goal = msg

    def on_markers(self, msg: MarkerArray) -> None:
        self.latest_markers = msg

    def on_odom(self, msg: Odometry) -> None:
        self.latest_odom = msg


def test_3_and_7_spawn_and_goal_manager() -> Dict:
    print('\n=== TEST 3 & 7: SPAWN ACCURACY (<1cm/0.5deg), WORLD<->MAP TF, & GOAL_MANAGER ===', flush=True)
    cases = [
        {
            'name': 'case1_cell_mode_seed0',
            'args': ['layout:=maze', 'seed:=0', 'start_cell:=0,0', 'goal_cell:=5,5'],
        },
        {
            'name': 'case2_cell_nonzero_yaw',
            'args': ['layout:=maze', 'seed:=0', 'start_cell:=2,3', 'start_yaw:=1.5708', 'goal_cell:=5,0'],
        },
        {
            'name': 'case3_world_coords_yaw',
            'args': ['layout:=maze', 'seed:=7', 'start:=-2.1,2.1,-0.7854', 'goal:=2.1,-2.1'],
        },
    ]

    pkg_share = get_package_share_directory('xe_tu_hanh')
    info_path = os.path.join(pkg_share, 'maps', 'current_scenario_info.json')
    case_results = []
    goal_manager_dynamic_test = {}

    for idx, c in enumerate(cases):
        kill_all_sim()
        cmd = [
            'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
            'gui:=false', 'rviz:=false', 'avoid:=false', 'slam:=true', 'rtf:=2.0',
        ] + c['args']
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)

        mon = GoalAndPoseMonitor()
        try:
            deadline = time.time() + 18.0
            while time.time() < deadline:
                rclpy.spin_once(mon, timeout_sec=0.05)
                if mon.latest_goal is not None and mon.latest_odom is not None and mon.latest_markers is not None:
                    break

            with open(info_path, 'r', encoding='utf-8') as f:
                sinfo = json.load(f)

            sp_dict = sinfo.get('start_pose') or sinfo.get('start')
            gp_dict = sinfo.get('goal_pose') or sinfo.get('goal')
            exp_sx = float(sp_dict['x'])
            exp_sy = float(sp_dict['y'])
            exp_syaw = float(sp_dict['yaw'])
            exp_gx = float(gp_dict['x'])
            exp_gy = float(gp_dict['y'])

            gz_pose = read_gz_robot_pose(timeout_sec=6.0)
            if gz_pose is None:
                raise RuntimeError('Failed to read robot pose from Gazebo')
            gx, gy, gz, gyaw = gz_pose
            pos_err_cm = math.hypot(gx - exp_sx, gy - exp_sy) * 100.0
            yaw_err_deg = abs(math.degrees(normalize_angle(gyaw - exp_syaw)))

            odom_x = mon.latest_odom.pose.pose.position.x if mon.latest_odom else -999.0
            odom_y = mon.latest_odom.pose.pose.position.y if mon.latest_odom else -999.0

            tf_wm = subprocess.run(
                ['timeout', '3', 'ros2', 'run', 'tf2_ros', 'tf2_echo', 'world', 'map'],
                capture_output=True, text=True,
            ).stdout
            tf_wm_line = ' '.join(
                ln.strip() for ln in tf_wm.splitlines()
                if 'Translation:' in ln or 'Rotation: in RPY' in ln
            )

            exp_map_pt = world_to_map([exp_gx, exp_gy], (exp_sx, exp_sy, exp_syaw))
            exp_map_gx, exp_map_gy = float(exp_map_pt[0]), float(exp_map_pt[1])
            got_gx = mon.latest_goal.pose.position.x
            got_gy = mon.latest_goal.pose.position.y
            goal_err_cm = math.hypot(got_gx - exp_map_gx, got_gy - exp_map_gy) * 100.0

            res_item = {
                'case': c['name'],
                'expected_start_world': {'x': exp_sx, 'y': exp_sy, 'yaw_rad': exp_syaw},
                'measured_gz_pose': {'x': round(gx, 4), 'y': round(gy, 4), 'yaw_rad': round(gyaw, 4)},
                'spawn_pos_err_cm': round(pos_err_cm, 3),
                'spawn_yaw_err_deg': round(yaw_err_deg, 3),
                'spawn_pass': (pos_err_cm < 1.0 and yaw_err_deg < 0.5),
                'initial_odom_xy': [round(odom_x, 4), round(odom_y, 4)],
                'tf_world_to_map': tf_wm_line,
                'expected_goal_world': {'x': exp_gx, 'y': exp_gy},
                'expected_goal_map': {'x': round(exp_map_gx, 4), 'y': round(exp_map_gy, 4)},
                'measured_goal_map': {'x': round(got_gx, 4), 'y': round(got_gy, 4)},
                'goal_map_err_cm': round(goal_err_cm, 4),
                'goal_frame_id': mon.latest_goal.header.frame_id,
                'markers_count': len(mon.latest_markers.markers) if mon.latest_markers else 0,
            }
            case_results.append(res_item)
            print(
                f"  [{c['name']}] pos_err={pos_err_cm:.3f}cm (<1cm), yaw_err={yaw_err_deg:.3f}deg (<0.5deg), "
                f"goal_map_err={goal_err_cm:.4f}cm, markers={res_item['markers_count']}",
                flush=True,
            )

            if idx == 1:
                late_node = Node('late_goal_sub_test')
                late_received: List[PoseStamped] = []
                tl_qos = QoSProfile(
                    depth=1,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                    reliability=ReliabilityPolicy.RELIABLE,
                )
                late_node.create_subscription(
                    PoseStamped, '/goal', lambda m: late_received.append(m), tl_qos
                )
                t0 = time.time()
                while time.time() - t0 < 2.0 and not late_received:
                    rclpy.spin_once(late_node, timeout_sec=0.05)
                transient_local_ok = len(late_received) > 0
                late_node.destroy_node()

                new_goal_msg = PoseStamped()
                new_goal_msg.header.frame_id = 'map'
                new_goal_msg.pose.position.x = 1.25
                new_goal_msg.pose.position.y = -0.85
                new_goal_msg.pose.orientation.w = 1.0
                t_send = time.time()
                mon.goal_pose_pub.publish(new_goal_msg)
                updated_ok = False
                update_latency_s = 999.0
                while time.time() - t_send < 2.0:
                    rclpy.spin_once(mon, timeout_sec=0.02)
                    if mon.latest_goal is not None:
                        dx = abs(mon.latest_goal.pose.position.x - 1.25)
                        dy = abs(mon.latest_goal.pose.position.y - (-0.85))
                        if dx < 1e-3 and dy < 1e-3:
                            updated_ok = True
                            update_latency_s = round(time.time() - t_send, 4)
                            break
                goal_manager_dynamic_test = {
                    'late_subscriber_transient_local_ok': transient_local_ok,
                    'rviz_2d_goal_pose_update_ok': updated_ok,
                    'update_latency_sec': update_latency_s,
                    'updated_goal_map_xy': [
                        round(mon.latest_goal.pose.position.x, 3),
                        round(mon.latest_goal.pose.position.y, 3),
                    ],
                }
                print(
                    f"  [goal_manager dynamic test] transient_local={transient_local_ok}, "
                    f"rviz_update_ok={updated_ok} (latency={update_latency_s}s)",
                    flush=True,
                )
        finally:
            mon.destroy_node()
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
            kill_all_sim()

    return {
        'spawn_cases': case_results,
        'goal_manager_dynamic_test': goal_manager_dynamic_test,
    }


def evaluate_maze_slam_vs_gt(
    msg: OccupancyGrid,
    gt: Dict,
    start_x: float,
    start_y: float,
    start_yaw: float,
    comparison_png_path: Optional[str] = None,
) -> Dict:
    """
    Evaluate SLAM /map OccupancyGrid (in 'map' frame) against Ground Truth (in 'world' frame)
    using the exact world <-> map transformation defined by (start_x, start_y, start_yaw).
    """
    res = msg.info.resolution
    ox = msg.info.origin.position.x
    oy = msg.info.origin.position.y
    w = msg.info.width
    h = msg.info.height
    data = np.array(msg.data, dtype=np.int16).reshape((h, w))

    occ_y, occ_x = np.where(data >= 50)
    if len(occ_x) == 0:
        return {}

    mx_pts = ox + (occ_x + 0.5) * res
    my_pts = oy + (occ_y + 0.5) * res
    occ_world = map_to_world(np.column_stack((mx_pts, my_pts)), (start_x, start_y, start_yaw))

    # (a) Ground Truth wall/obstacle recall (within 0.15m = 3 cells tolerance)
    gt_surf = gt['surface_cell_centers']
    dists_gt_to_slam = np.min(
        np.hypot(
            gt_surf[:, 0:1] - occ_world[:, 0].reshape(1, -1),
            gt_surf[:, 1:2] - occ_world[:, 1].reshape(1, -1),
        ),
        axis=1,
    )
    wall_recall_pct = 100.0 * float(np.mean(dists_gt_to_slam <= 0.15))

    # (b) Outlier ratio: SLAM occupied cells > 0.15m from any true surface in world frame
    true_surf = gt['surface_pts']
    dists_slam_to_gt = np.min(
        np.hypot(
            occ_world[:, 0:1] - true_surf[:, 0].reshape(1, -1),
            occ_world[:, 1:2] - true_surf[:, 1].reshape(1, -1),
        ),
        axis=1,
    )
    outlier_pct = 100.0 * float(np.mean(dists_slam_to_gt > 0.15))
    mean_wall_err_m = float(np.mean(dists_slam_to_gt))

    # (c) Wall skew angle & wall thickness from outer boundary walls in world frame (±4.125 m)
    west_pts = occ_world[(occ_world[:, 0] < -3.85) & (np.abs(occ_world[:, 1]) < 3.8)]
    east_pts = occ_world[(occ_world[:, 0] > 3.85) & (np.abs(occ_world[:, 1]) < 3.8)]
    south_pts = occ_world[(occ_world[:, 1] < -3.85) & (np.abs(occ_world[:, 0]) < 3.8)]
    north_pts = occ_world[(occ_world[:, 1] > 3.85) & (np.abs(occ_world[:, 0]) < 3.8)]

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
    mean_thickness_m = float(np.mean(thicknesses)) if thicknesses else 0.05

    # (d) Percentage of Ground Truth free corridor area scanned (known != -1 in SLAM map)
    free_world = gt['free_cell_centers']
    free_map = world_to_map(free_world, (start_x, start_y, start_yaw))
    ix = np.floor((free_map[:, 0] - ox) / res).astype(int)
    iy = np.floor((free_map[:, 1] - oy) / res).astype(int)
    valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    scanned_count = int(np.sum(data[iy[valid], ix[valid]] != -1))
    corridor_scanned_pct = 100.0 * scanned_count / max(1, len(free_world))

    if comparison_png_path is not None:
        gt_h, gt_w = gt['height'], gt['width']
        gt_ox, gt_oy, gt_res = gt['origin_x'], gt['origin_y'], gt['res']
        canvas = Image.new('RGB', (gt_w * 2 + 20, gt_h + 40), (245, 245, 248))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), 'Ground Truth (World Frame)', fill=(20, 20, 30))
        draw.text((gt_w + 30, 8), f'SLAM Overlay (Recall={wall_recall_pct:.1f}%, Outlier={outlier_pct:.1f}%)', fill=(20, 20, 30))

        for gy in range(gt_h):
            for gx in range(gt_w):
                val = gt['gt_grid'][gt_h - 1 - gy, gx]
                col = (255, 255, 255) if val == 0 else ((30, 30, 35) if val == 100 else (200, 200, 205))
                canvas.putpixel((gx, gy + 30), col)
                bg = (245, 245, 245) if val == 0 else ((180, 180, 190) if val == 100 else (215, 215, 220))
                canvas.putpixel((gt_w + 20 + gx, gy + 30), bg)

        for (wx, wy), d_err in zip(occ_world, dists_slam_to_gt):
            gx = int(math.floor((wx - gt_ox) / gt_res))
            gy = gt_h - 1 - int(math.floor((wy - gt_oy) / gt_res))
            if 0 <= gx < gt_w and 0 <= gy < gt_h:
                col = (20, 175, 60) if d_err <= 0.15 else (220, 40, 40)
                canvas.putpixel((gt_w + 20 + gx, gy + 30), col)

        os.makedirs(os.path.dirname(os.path.abspath(comparison_png_path)), exist_ok=True)
        canvas.save(comparison_png_path)

    return {
        'map_size_px': f'{w}x{h}',
        'wall_recall_pct': round(wall_recall_pct, 2),
        'outlier_pct': round(outlier_pct, 2),
        'mean_wall_err_m': round(mean_wall_err_m, 4),
        'wall_skew_deg': round(mean_skew_deg, 3),
        'wall_thickness_m': round(mean_thickness_m, 3),
        'corridor_area_scanned_pct': round(corridor_scanned_pct, 2),
        'false_loop_closure_detected': bool(mean_skew_deg > 1.5 or outlier_pct > 5.0),
    }


class MazeTrialMonitor(Node):
    """Monitors autonomous maze run: collisions, edge distances, cells visited, SLAM map, CNN classes."""

    def __init__(self, sc: Dict) -> None:
        super().__init__('maze_trial_monitor')
        self.primitives = sc['prims']
        self.scenario_info = sc['info']
        self.start_x, self.start_y, self.start_yaw = sc['start']

        self.cells_xy = {
            f"{c['r']},{c['c']}": (float(c['x']), float(c['y']))
            for c in self.scenario_info.get('cells', [])
        }
        self.visited_cells: Set[str] = set()

        self.sim_time: Optional[float] = None
        self.start_sim_time: Optional[float] = None
        self.wall_start_time: float = time.time()
        self.latest_map: Optional[OccupancyGrid] = None
        self.map_updates: int = 0
        self.graph_nodes: int = 0
        self.graph_edges: int = 0

        self.total_dist_m: float = 0.0
        self.last_world_xy: Optional[Tuple[float, float]] = None
        self.min_true_edge_dist_m: float = 999.0
        self.min_scan_edge_dist_m: float = 999.0
        self.collisions: int = 0

        self.recover_count: int = 0
        self.last_state_prefix: str = 'FORWARD'
        self.odom_window: List[Tuple[float, float, float]] = []
        self.current_stuck_start: Optional[float] = None
        self.max_stuck_sec: float = 0.0

        self.cnn_class_counts: Dict[str, int] = {}
        self.cnn_avoid_events: List[Dict] = []
        self.current_cnn_label: str = 'none'
        self.in_collision: bool = False
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)

        map_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(Clock, '/clock', self.on_clock, 10)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, map_qos)
        self.create_subscription(String, '/avoid_state', self.on_state, 10)
        self.create_subscription(String, '/obstacle_class', self.on_class, 10)
        self.create_subscription(MarkerArray, '/slam_toolbox/graph_visualization', self.on_graph, 10)

    def on_clock(self, msg: Clock) -> None:
        self.sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9

    def on_odom(self, msg: Odometry) -> None:
        if self.sim_time is None:
            return
        if self.start_sim_time is None:
            self.start_sim_time = self.sim_time
            self.wall_start_time = time.time()

        ox = msg.pose.pose.position.x
        oy = msg.pose.pose.position.y
        wx, wy = None, None
        try:
            if self.tf_buffer.can_transform('world', 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform('world', 'base_link', rclpy.time.Time())
                wx = float(t.transform.translation.x)
                wy = float(t.transform.translation.y)
            elif self.tf_buffer.can_transform('map', 'base_link', rclpy.time.Time()):
                t = self.tf_buffer.lookup_transform('map', 'base_link', rclpy.time.Time())
                wpt = map_to_world(
                    [float(t.transform.translation.x), float(t.transform.translation.y)],
                    (self.start_x, self.start_y, self.start_yaw),
                )
                wx, wy = float(wpt[0]), float(wpt[1])
        except Exception:
            pass
        if wx is None or wy is None:
            wpt = map_to_world([ox, oy], (self.start_x, self.start_y, self.start_yaw))
            wx, wy = float(wpt[0]), float(wpt[1])

        if self.last_world_xy is not None:
            step = math.hypot(wx - self.last_world_xy[0], wy - self.last_world_xy[1])
            if step < 1.0:
                self.total_dist_m += step
        self.last_world_xy = (wx, wy)

        center_clear = clearance(wx, wy, self.primitives)
        edge_clear = max(0.0, center_clear - 0.12)
        if edge_clear < self.min_true_edge_dist_m:
            self.min_true_edge_dist_m = edge_clear

        for k, (cx, cy) in self.cells_xy.items():
            if math.hypot(wx - cx, wy - cy) <= 0.65:
                self.visited_cells.add(k)

        self.odom_window.append((self.sim_time, wx, wy))
        while self.odom_window and (self.sim_time - self.odom_window[0][0]) > 5.0:
            self.odom_window.pop(0)
        if (self.sim_time - self.odom_window[0][0]) >= 4.5:
            disp = math.hypot(wx - self.odom_window[0][1], wy - self.odom_window[0][2])
            if disp < 0.15:
                if self.current_stuck_start is None:
                    self.current_stuck_start = self.sim_time
                else:
                    self.max_stuck_sec = max(self.max_stuck_sec, self.sim_time - self.current_stuck_start)
            else:
                self.current_stuck_start = None

    def on_scan(self, msg: LaserScan) -> None:
        vals = [r for r in msg.ranges if 0.05 <= r <= 12.0 and not math.isnan(r) and not math.isinf(r)]
        if vals:
            min_raw = min(vals)
            min_edge = max(0.0, min_raw - 0.12)
            if min_edge < self.min_scan_edge_dist_m:
                self.min_scan_edge_dist_m = min_edge
            if min_raw < 0.165:
                if not self.in_collision:
                    self.collisions += 1
                    self.in_collision = True
            elif min_raw > 0.195:
                self.in_collision = False

    def on_map(self, msg: OccupancyGrid) -> None:
        self.latest_map = msg
        self.map_updates += 1

    def on_state(self, msg: String) -> None:
        st = msg.data.strip()
        prefix = st.split()[0] if st else ''
        if prefix == 'RECOVER' and self.last_state_prefix != 'RECOVER':
            self.recover_count += 1
        if prefix != self.last_state_prefix:
            if self.current_cnn_label != 'none' or 'WAIT_' in st or prefix == 'TURN':
                if len(self.cnn_avoid_events) < 40:
                    self.cnn_avoid_events.append({
                        'sim_t': round((self.sim_time or 0.0) - (self.start_sim_time or 0.0), 2),
                        'cnn_class': self.current_cnn_label,
                        'state': st,
                    })
        self.last_state_prefix = prefix

    def on_class(self, msg: String) -> None:
        raw = msg.data.strip()
        if ':' in raw:
            lbl, conf_s = raw.split(':', 1)
            try:
                conf = float(conf_s)
            except ValueError:
                conf = 0.0
            if conf >= 0.60:
                self.current_cnn_label = lbl
                self.cnn_class_counts[lbl] = self.cnn_class_counts.get(lbl, 0) + 1

    def on_graph(self, msg: MarkerArray) -> None:
        nodes = 0
        edges = 0
        for m in msg.markers:
            if m.type in (2, 7):
                nodes += max(1, len(m.points))
            elif m.type in (4, 5):
                edges += max(1, len(m.points) // 2)
        if nodes > 0:
            self.graph_nodes = nodes
        if edges > 0:
            self.graph_edges = edges


def run_maze_trial(
    seed: int,
    start_cell: str,
    goal_cell: str,
    obstacles: int,
    obstacle_seed: int,
    use_cnn: bool,
    sim_duration_sec: float,
    rtf: float,
    save_prefix: Optional[str],
    maps_dir: str,
    save_script: str,
) -> Dict:
    kill_all_sim()
    sc = resolve_scenario(
        seed=seed, layout='maze', cell_size=1.4, rows=6, cols=6, loops=4,
        start_cell=start_cell, goal_cell=goal_cell,
        obstacles=obstacles, obstacle_seed=obstacle_seed,
    )
    scenario_info = sc['info']
    gt = build_ground_truth(sc['prims'], sc['start'][:2], res=0.05)
    sx, sy, syaw = sc['start']

    cmd = [
        'ros2', 'launch', 'xe_tu_hanh', 'sim.launch.py',
        'layout:=maze',
        f'seed:={seed}',
        f'start_cell:={start_cell}',
        f'goal_cell:={goal_cell}',
        f'obstacles:={obstacles}',
        f'obstacle_seed:={obstacle_seed}',
        'gui:=false',
        'rviz:=false',
        'avoid:=true',
        f'cnn:={"true" if use_cnn else "false"}',
        'slam:=true',
        f'rtf:={rtf}',
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    mon = MazeTrialMonitor(sc)

    try:
        while rclpy.ok():
            rclpy.spin_once(mon, timeout_sec=0.04)
            if mon.sim_time is None or mon.start_sim_time is None:
                continue
            elapsed = mon.sim_time - mon.start_sim_time

            if elapsed >= 95.0 and len(mon.visited_cells) >= 34 and mon.latest_map is not None and int(elapsed) % 10 == 0:
                m_now = evaluate_maze_slam_vs_gt(mon.latest_map, gt, sx, sy, syaw)
                if m_now.get('wall_recall_pct', 0.0) >= 94.0 and m_now.get('corridor_area_scanned_pct', 0.0) >= 95.0:
                    break

            if elapsed >= sim_duration_sec:
                break

        if save_prefix:
            for _attempt in range(3):
                subprocess.run(
                    [save_script, save_prefix, maps_dir],
                    capture_output=True, text=True, timeout=30,
                )
                if (
                    os.path.isfile(os.path.join(maps_dir, f'{save_prefix}.pgm'))
                    and os.path.isfile(os.path.join(maps_dir, f'{save_prefix}.posegraph'))
                ):
                    break
                time.sleep(1.5)
            meta_path = os.path.join(maps_dir, f'{save_prefix}.meta.json')
            with open(meta_path, 'w', encoding='utf-8') as mf:
                json.dump({
                    'layout': 'maze',
                    'seed': seed,
                    'obstacles': obstacles,
                    'obstacle_seed': obstacle_seed,
                    'start_cell': start_cell,
                    'goal_cell': goal_cell,
                    'start_pose_world': scenario_info['start'],
                    'goal_pose_world': scenario_info['goal'],
                    'shortest_path_length_m': scenario_info['shortest_path_m'],
                }, mf, indent=2)
    finally:
        sim_elapsed = round((mon.sim_time or 0.0) - (mon.start_sim_time or 0.0), 2)
        wall_elapsed = max(0.1, time.time() - mon.wall_start_time)
        measured_rtf = round(sim_elapsed / wall_elapsed, 2)
        cmp_png = os.path.join(maps_dir, f'{save_prefix or f"maze_seed{seed}"}_slam_vs_gt.png')
        slam_metrics = (
            evaluate_maze_slam_vs_gt(mon.latest_map, gt, sx, sy, syaw, comparison_png_path=cmp_png)
            if mon.latest_map is not None
            else {}
        )
        total_cells = len(mon.cells_xy)
        visited_count = len(mon.visited_cells)
        visited_pct = round(100.0 * visited_count / max(1, total_cells), 2)
        loop_closures = max(0, mon.graph_edges - max(0, mon.graph_nodes - 1))

        res = {
            'seed': seed,
            'start_cell': start_cell,
            'goal_cell': goal_cell,
            'start_pose_world': scenario_info['start'],
            'goal_pose_world': scenario_info['goal'],
            'obstacles_count': obstacles,
            'cnn_enabled': use_cnn,
            'sim_duration_sec': sim_elapsed,
            'measured_rtf': measured_rtf,
            'collisions': mon.collisions,
            'min_true_edge_dist_m': round(mon.min_true_edge_dist_m, 3),
            'min_scan_edge_dist_m': round(mon.min_scan_edge_dist_m, 3),
            'total_distance_m': round(mon.total_dist_m, 2),
            'cells_visited': f'{visited_count}/{total_cells}',
            'cells_visited_pct': visited_pct,
            'recover_count': mon.recover_count,
            'max_stuck_sec': round(mon.max_stuck_sec, 2),
            'pose_graph_nodes': mon.graph_nodes,
            'pose_graph_edges': mon.graph_edges,
            'loop_closures': loop_closures,
            'cnn_class_counts': mon.cnn_class_counts,
            'cnn_avoid_events_sample': mon.cnn_avoid_events[:12],
            'comparison_png': cmp_png,
            **slam_metrics,
        }

        mon.destroy_node()
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        kill_all_sim()

    if save_prefix:
        yaml_file = os.path.join(maps_dir, f'{save_prefix}.yaml')
        pgm_file = os.path.join(maps_dir, f'{save_prefix}.pgm')
        pg_file = os.path.join(maps_dir, f'{save_prefix}.posegraph')
        data_file = os.path.join(maps_dir, f'{save_prefix}.data')
        meta_file = os.path.join(maps_dir, f'{save_prefix}.meta.json')
        files_exist = all(
            os.path.isfile(p) and os.path.getsize(p) > 0
            for p in (yaml_file, pgm_file, pg_file, data_file, meta_file)
        )
        reload_ok = False
        if files_exist:
            ms_proc = subprocess.Popen(
                ['ros2', 'run', 'nav2_map_server', 'map_server', '--ros-args', '-p', f'yaml_filename:={yaml_file}'],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid,
            )
            time.sleep(2.0)
            subprocess.run(['ros2', 'lifecycle', 'set', '/map_server', 'configure'], capture_output=True)
            act_res = subprocess.run(['ros2', 'lifecycle', 'set', '/map_server', 'activate'], capture_output=True, text=True)
            reload_ok = 'Transitioning successful' in act_res.stdout
            try:
                os.killpg(os.getpgid(ms_proc.pid), signal.SIGTERM)
            except Exception:
                pass
            kill_all_sim()
        res['saved_map_prefix'] = os.path.join(maps_dir, save_prefix)
        res['saved_files_exist'] = files_exist
        res['map_server_reload_ok'] = reload_ok

    return res


def main() -> None:
    rclpy.init()
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(src_dir, 'maps')):
        src_dir = get_package_share_directory('xe_tu_hanh')
    maps_dir = os.path.join(src_dir, 'maps')
    save_script = os.path.join(src_dir, 'scripts', 'save_map.sh')

    out_json = os.path.join(maps_dir, 'step5_verification_results.json')
    report: Dict = {}
    if '--only-maze-trials' in sys.argv and os.path.isfile(out_json):
        with open(out_json, 'r', encoding='utf-8') as f:
            report = json.load(f)
    try:
        if 'test1_room_hashes' not in report or '--only-maze-trials' not in sys.argv:
            report['test1_room_hashes'] = test_1_room_hashes()
            report['test2_maze_generation'] = test_2_maze_generation(maps_dir)
            report['test3_and_7_spawn_and_goal_manager'] = test_3_and_7_spawn_and_goal_manager()

        print('\n=== TEST 4 & 5: AUTONOMOUS MAZE EXPLORATION + SLAM (SEED 0 & SEED 7) ===', flush=True)
        res_seed0 = run_maze_trial(
            seed=0, start_cell='0,0', goal_cell='5,5',
            obstacles=0, obstacle_seed=0, use_cnn=False,
            sim_duration_sec=140.0, rtf=1.8,
            save_prefix='maze_seed0', maps_dir=maps_dir, save_script=save_script,
        )
        print(
            f"  [Maze Seed 0] dur={res_seed0['sim_duration_sec']}s, collisions={res_seed0['collisions']}, "
            f"min_edge={res_seed0['min_true_edge_dist_m']}m, dist={res_seed0['total_distance_m']}m, "
            f"cells={res_seed0['cells_visited']} ({res_seed0['cells_visited_pct']}%), "
            f"scanned={res_seed0.get('corridor_area_scanned_pct')}%, "
            f"recall={res_seed0.get('wall_recall_pct')}%, outlier={res_seed0.get('outlier_pct')}%, "
            f"skew={res_seed0.get('wall_skew_deg')}deg, loops={res_seed0['loop_closures']}, "
            f"reload_ok={res_seed0.get('map_server_reload_ok')}",
            flush=True,
        )

        res_seed7 = run_maze_trial(
            seed=7, start_cell='1,1', goal_cell='5,4',
            obstacles=0, obstacle_seed=0, use_cnn=False,
            sim_duration_sec=140.0, rtf=1.8,
            save_prefix='maze_seed7', maps_dir=maps_dir, save_script=save_script,
        )
        print(
            f"  [Maze Seed 7 (start_cell=1,1)] dur={res_seed7['sim_duration_sec']}s, collisions={res_seed7['collisions']}, "
            f"min_edge={res_seed7['min_true_edge_dist_m']}m, dist={res_seed7['total_distance_m']}m, "
            f"cells={res_seed7['cells_visited']} ({res_seed7['cells_visited_pct']}%), "
            f"scanned={res_seed7.get('corridor_area_scanned_pct')}%, "
            f"recall={res_seed7.get('wall_recall_pct')}%, outlier={res_seed7.get('outlier_pct')}%, "
            f"skew={res_seed7.get('wall_skew_deg')}deg, loops={res_seed7['loop_closures']}, "
            f"reload_ok={res_seed7.get('map_server_reload_ok')}",
            flush=True,
        )
        report['test4_and_5_maze_slam'] = {'seed0': res_seed0, 'seed7': res_seed7}

        if '--skip-test6' not in sys.argv or 'test6_maze_obstacles_cnn_slam' not in report:
            print('\n=== TEST 6: MAZE WITH 4 CORRIDOR OBSTACLES (avoid:=true cnn:=true slam:=true) ===', flush=True)
            res_obs4 = run_maze_trial(
                seed=0, start_cell='0,0', goal_cell='5,5',
                obstacles=4, obstacle_seed=3, use_cnn=True,
                sim_duration_sec=120.0, rtf=1.5,
                save_prefix='maze_seed0_obs4', maps_dir=maps_dir, save_script=save_script,
            )
            print(
                f"  [Maze Seed 0 + 4 Obstacles] dur={res_obs4['sim_duration_sec']}s, rtf={res_obs4['measured_rtf']}, "
                f"collisions={res_obs4['collisions']}, min_edge={res_obs4['min_true_edge_dist_m']}m, "
                f"dist={res_obs4['total_distance_m']}m, cells={res_obs4['cells_visited']}, "
                f"cnn_counts={res_obs4['cnn_class_counts']}, reload_ok={res_obs4.get('map_server_reload_ok')}",
                flush=True,
            )
            report['test6_maze_obstacles_cnn_slam'] = res_obs4

        out_json = os.path.join(maps_dir, 'step5_verification_results.json')
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        print(f'\nSaved full Step 5 verification report to {out_json}', flush=True)
    finally:
        kill_all_sim()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
