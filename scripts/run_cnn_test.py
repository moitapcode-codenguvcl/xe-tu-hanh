#!/usr/bin/env python3
"""Comprehensive verification suite for Step 4 (Parts 5 & 6):
  - Part 5: Node A /scan watchdog test (cut /scan for 3s, verify stop in ~0.5s & recovery).
  - Part 6.2: Live world classification accuracy across distances (0.6, 1.0, 1.5, 2.0, 3.0 m)
              and classes (box, cylinder, person, vehicle, none) + dynamic approach sequence.
  - Part 6.3: Live Node B -> Node A reaction comparison (person vs box slowdown & turn distances).
  - Part 6.4: Fault injection (kill Node B mid-run; inject black & white-noise camera frames).
  - Part 6.5: CPU usage, inference latency (ms), and Gazebo RTF measurement with cnn:=true.
"""

import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage, LaserScan
from std_msgs.msg import String

import gz.transport
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.pose_v_pb2 import Pose_V

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from world_geometry import yaw_to_quat  # noqa: E402


class Step4VerifierNode(Node):
    def __init__(self) -> None:
        super().__init__("step4_verifier_node")
        self.latest_class: Optional[str] = None
        self.latest_class_wall: float = 0.0
        self.class_history: List[Tuple[float, str]] = []

        self.latest_cmd: Twist = Twist()
        self.latest_cmd_wall: float = 0.0
        self.latest_state: str = ""
        self.latest_scan: Optional[LaserScan] = None
        self.latest_odom: Optional[Odometry] = None
        self.latest_annot: Optional[RosImage] = None
        self.sim_time_history: List[Tuple[float, float]] = []  # (wall, sim)

        self.scan_forward_enabled: bool = False
        self.pub_scan_gated = self.create_publisher(LaserScan, "/scan_gated", 10)
        self.pub_cam_override = self.create_publisher(RosImage, "/camera/image_raw", 10)

        self.create_subscription(String, "/obstacle_class", self._class_cb, 10)
        self.create_subscription(Twist, "/cmd_vel", self._cmd_cb, 10)
        self.create_subscription(String, "/avoid_state", self._state_cb, 10)
        self.create_subscription(LaserScan, "/scan", self._scan_cb, 10)
        self.create_subscription(Odometry, "/odom", self._odom_cb, 10)
        self.create_subscription(RosImage, "/camera/annotated", self._annot_cb, 10)

    def _class_cb(self, msg: String) -> None:
        now_w = time.monotonic()
        self.latest_class = msg.data
        self.latest_class_wall = now_w
        self.class_history.append((now_w, msg.data))

    def _cmd_cb(self, msg: Twist) -> None:
        self.latest_cmd = msg
        self.latest_cmd_wall = time.monotonic()

    def _state_cb(self, msg: String) -> None:
        self.latest_state = msg.data

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        sim_t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        self.sim_time_history.append((time.monotonic(), sim_t))
        if self.scan_forward_enabled:
            self.pub_scan_gated.publish(msg)

    def _odom_cb(self, msg: Odometry) -> None:
        self.latest_odom = msg

    def _annot_cb(self, msg: RosImage) -> None:
        self.latest_annot = msg

    def front_edge_dist(self) -> float:
        msg = self.latest_scan
        if msg is None:
            return 12.0
        half = math.radians(32.0)
        ang = msg.angle_min
        inc = msg.angle_increment
        vals = []
        for r in msg.ranges:
            if -half <= ang <= half:
                if not math.isnan(r) and not math.isinf(r) and 0.05 <= r <= 12.0:
                    edge = max(0.0, r - 0.16 / max(abs(math.cos(ang)), 1e-3))
                    vals.append(edge)
            ang += inc
        return min(vals) if vals else 12.0

    def spin_for(self, duration_sec: float) -> None:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < duration_sec:
            rclpy.spin_once(self, timeout_sec=0.02)


def set_poses_gz(gz_node: gz.transport.Node, pose_list: List[Tuple[str, float, float, float, float]]) -> None:
    req_v = Pose_V()
    for name, x, y, z, yaw in pose_list:
        p = req_v.pose.add()
        p.name = name
        p.position.x = x
        p.position.y = y
        p.position.z = z
        qx, qy, qz, qw = yaw_to_quat(yaw)
        p.orientation.x = qx
        p.orientation.y = qy
        p.orientation.z = qz
        p.orientation.w = qw
    gz_node.request("/world/room_world/set_pose_vector", req_v, Pose_V, Boolean, 2000)


def main() -> None:
    pkg_src = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
    results: Dict[str, Any] = {}

    subprocess.run(["pkill", "-9", "-f", "[g]z-sim"], check=False)
    subprocess.run(["pkill", "-9", "-f", "parameter_bridge"], check=False)
    subprocess.run(["pkill", "-9", "-f", "avoid_obstacle"], check=False)
    subprocess.run(["pkill", "-9", "-f", "classify_obstacle"], check=False)
    time.sleep(1.0)

    # Launch simulation with special:=4 (has person, vehicle, cylinder, box) and cnn:=true, avoid:=false initially
    launch_proc = subprocess.Popen(
        [
            "ros2",
            "launch",
            "xe_tu_hanh",
            "sim.launch.py",
            "gui:=false",
            "rviz:=false",
            "avoid:=false",
            "cnn:=true",
            "slam:=false",
            "seed:=0",
            "special:=4",
        ],
        stdout=open("/tmp/step4_sim.log", "w"),
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )

    rclpy.init()
    node = Step4VerifierNode()
    gz_node = gz.transport.Node()

    try:
        print("Waiting for simulation (/scan and /obstacle_class) to come online...")
        t_wait = time.monotonic()
        while (time.monotonic() - t_wait) < 25.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.latest_scan is not None and node.latest_class is not None:
                break
        if node.latest_scan is None or node.latest_class is None:
            raise RuntimeError("Simulation or classify_obstacle failed to start")
        print(f"Online! Initial /obstacle_class = {node.latest_class}")

        # All movable obstacle names in seed=0, special=4:
        # pillar_1..4, obstacle_person_1, obstacle_vehicle_2, obstacle_person_3, obstacle_vehicle_4, obstacle_cyl_5, obstacle_box_6
        all_obs = [
            ("pillar_1", 0.30),
            ("pillar_2", 0.30),
            ("pillar_3", 0.30),
            ("pillar_4", 0.30),
            ("obstacle_person_1", 0.0),
            ("obstacle_vehicle_2", 0.0),
            ("obstacle_person_3", 0.0),
            ("obstacle_vehicle_4", 0.0),
            ("obstacle_cyl_5", 0.25),
            ("obstacle_box_6", 0.25),
        ]

        def park_all_except(active_name: Optional[str], ox: float = 1.5, oy: float = 0.0, oyaw: float = 0.0) -> None:
            poses = []
            for idx, (nm, z_g) in enumerate(all_obs):
                if nm == active_name:
                    poses.append((nm, ox, oy, z_g, oyaw))
                else:
                    poses.append((nm, 35.0 + idx * 2.5, 35.0, -10.0, 0.0))
            set_poses_gz(gz_node, poses)

        # =========================================================================
        # PART 6.2A: LIVE WORLD STATIC CLASSIFICATION AT DISTANCES 0.6, 1.0, 1.5, 2.0, 3.0 m
        # =========================================================================
        print("\n=== PART 6.2A: LIVE WORLD STATIC CLASSIFICATION ACROSS DISTANCES ===")
        target_map = {
            "box": ("obstacle_box_6", 0.35),
            "cylinder": ("obstacle_cyl_5", 0.0),
            "person": ("obstacle_person_1", 3.14159),
            "vehicle": ("obstacle_vehicle_2", 0.65),
            "none": (None, 0.0),
        }
        distances = [0.6, 1.0, 1.5, 2.0, 3.0]
        static_records: List[Dict[str, Any]] = []

        for cls_name, (ent_name, ent_yaw) in target_map.items():
            for d in distances:
                # Place object at (1.5, 0.0) and robot at (1.5 - d, 0.0, yaw=0.0) looking straight at object
                ox, oy = 1.5, 0.0
                rx = ox - d
                ry = 0.0
                park_all_except(ent_name, ox=ox, oy=oy, oyaw=ent_yaw)
                set_poses_gz(gz_node, [("xe_tu_hanh", rx, ry, 0.033, 0.0)])

                # Wait for new camera frames + fresh CNN inference (~0.8s)
                node.spin_for(0.95)
                raw_msg = node.latest_class or "none:0.0"
                pred_lbl, pred_conf_s = raw_msg.split(":", 1)
                pred_conf = float(pred_conf_s)
                correct = (pred_lbl == cls_name)
                rec = {
                    "true_class": cls_name,
                    "distance_m": d,
                    "pred_class": pred_lbl,
                    "confidence": pred_conf,
                    "correct": correct,
                }
                static_records.append(rec)
                print(
                    f"  True={cls_name:<9s} | dist={d:.1f}m | Pred={pred_lbl:<9s} "
                    f"(conf={pred_conf:.2f}) | {'OK' if correct else 'MISS'}"
                )

        by_dist = {
            f"{d:.1f}m": round(
                100.0 * sum(1 for r in static_records if r["distance_m"] == d and r["correct"]) / len(target_map), 1
            )
            for d in distances
        }
        by_class = {
            c: round(
                100.0 * sum(1 for r in static_records if r["true_class"] == c and r["correct"]) / len(distances), 1
            )
            for c in target_map
        }
        overall_live_acc = round(100.0 * sum(1 for r in static_records if r["correct"]) / len(static_records), 2)
        results["part6_2_static"] = {
            "records": static_records,
            "accuracy_by_distance_pct": by_dist,
            "accuracy_by_class_pct": by_class,
            "overall_accuracy_pct": overall_live_acc,
        }
        print("Accuracy by distance:", by_dist)
        print("Accuracy by class   :", by_class)
        print(f"Overall Live World Accuracy: {overall_live_acc:.2f}%")

        # =========================================================================
        # PART 6.5: MEASURE CPU, INFERENCE LATENCY, AND GAZEBO RTF WITH CNN:=TRUE
        # =========================================================================
        print("\n=== PART 6.5: CPU, INFERENCE LATENCY, AND RTF MEASUREMENT ===")
        node.class_history.clear()
        node.sim_time_history.clear()
        node.spin_for(6.0)

        # Measure RTF over the 6s window
        if len(node.sim_time_history) >= 2:
            w0, s0 = node.sim_time_history[0]
            w1, s1 = node.sim_time_history[-1]
            rtf_measured = (s1 - s0) / max(1e-3, w1 - w0)
        else:
            rtf_measured = 1.0

        cnn_hz = (len(node.class_history) - 1) / max(
            1e-3, node.class_history[-1][0] - node.class_history[0][0]
        ) if len(node.class_history) >= 2 else 0.0

        # Measure CPU% of classify_obstacle via ps
        ps_out = subprocess.check_output(
            ["ps", "-C", "classify_obstacle", "-o", "%cpu,%mem", "--no-headers"],
            text=True,
        ).strip()
        cpu_pct, mem_pct = (0.0, 0.0)
        if ps_out:
            parts = ps_out.splitlines()[0].split()
            cpu_pct = float(parts[0])
            mem_pct = float(parts[1])

        # Benchmark direct inference latency (ms) on 50 frames using ObstacleCNN
        from xe_tu_hanh.classify_obstacle import ObstacleCNN
        import torch
        from PIL import Image as PILImage

        m_bench = ObstacleCNN(5)
        m_bench.eval()
        torch.set_num_threads(1)
        dummy_rgb = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        latencies_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            pil_i = PILImage.fromarray(dummy_rgb).resize((64, 64), PILImage.Resampling.BILINEAR)
            arr_i = np.asarray(pil_i, dtype=np.float32) / 255.0
            ten_i = (torch.from_numpy(arr_i.transpose(2, 0, 1)).unsqueeze(0) - 0.5) / 0.5
            with torch.no_grad():
                _ = torch.softmax(m_bench(ten_i), dim=1)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        results["part6_5_performance"] = {
            "inference_latency_mean_ms": round(float(np.mean(latencies_ms)), 2),
            "inference_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
            "inference_latency_max_ms": round(float(np.max(latencies_ms)), 2),
            "classify_obstacle_rate_hz": round(cnn_hz, 2),
            "classify_obstacle_cpu_pct": cpu_pct,
            "classify_obstacle_mem_pct": mem_pct,
            "gazebo_rtf_with_cnn": round(rtf_measured, 3),
            "annotated_image_published": node.latest_annot is not None,
        }
        print("Performance metrics:", json.dumps(results["part6_5_performance"], indent=2))

        # =========================================================================
        # PART 6.2B & PART 6.3: DYNAMIC APPROACH & PERSON VS BOX REACTION COMPARISON
        # =========================================================================
        print("\n=== PART 6.2B & 6.3: LIVE AUTONOMOUS APPROACH (PERSON VS BOX) ===")
        avoid_config_path = os.path.join(pkg_src, "config", "avoid_params.yaml")
        avoid_proc = subprocess.Popen(
            [
                "ros2",
                "run",
                "xe_tu_hanh",
                "avoid_obstacle",
                "--ros-args",
                "--params-file",
                avoid_config_path,
                "-p",
                "use_sim_time:=true",
            ],
            stdout=open("/tmp/step4_avoid.log", "w"),
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        node.spin_for(1.5)

        def run_approach_trial(target_cls: str, ent_name: str, ent_yaw: float) -> Dict[str, Any]:
            # Stop robot & reset pose at (-1.2, 0.0, yaw=0.0) facing obstacle at (1.5, 0.0) -> initial center dist 2.7m (edge ~2.35m)
            park_all_except(ent_name, ox=1.5, oy=0.0, oyaw=ent_yaw)
            set_poses_gz(gz_node, [("xe_tu_hanh", -1.2, 0.0, 0.033, 0.0)])
            node.spin_for(0.6)

            timeline = []
            slowdown_dist_detected: Optional[float] = None
            turn_dist_detected: Optional[float] = None
            reached_max_speed = False

            t0 = time.monotonic()
            while (time.monotonic() - t0) < 9.0:
                rclpy.spin_once(node, timeout_sec=0.04)
                f_dist = node.front_edge_dist()
                v_lin = float(node.latest_cmd.linear.x)
                w_ang = float(node.latest_cmd.angular.z)
                st = node.latest_state
                cls_msg = node.latest_class or "none:0.0"

                if v_lin >= 0.35:
                    reached_max_speed = True

                if reached_max_speed and slowdown_dist_detected is None and v_lin < 0.35 and "FORWARD" in st:
                    slowdown_dist_detected = round(f_dist, 3)

                if turn_dist_detected is None and st.startswith("TURN"):
                    turn_dist_detected = round(f_dist, 3)

                timeline.append(
                    {
                        "t_sec": round(time.monotonic() - t0, 2),
                        "front_edge_dist_m": round(f_dist, 3),
                        "cnn_msg": cls_msg,
                        "cmd_lin": round(v_lin, 3),
                        "cmd_ang": round(w_ang, 3),
                        "state": st,
                    }
                )
                if turn_dist_detected is not None and (time.monotonic() - t0) > 4.5:
                    break

            # Sample ~8 representative steps from the timeline
            step_stride = max(1, len(timeline) // 8)
            sampled = timeline[::step_stride][:10]
            return {
                "target_class": target_cls,
                "slowdown_start_edge_dist_m": slowdown_dist_detected,
                "turn_enter_edge_dist_m": turn_dist_detected,
                "timeline_sample": sampled,
            }

        person_trial = run_approach_trial("person", "obstacle_person_1", 3.14159)
        box_trial = run_approach_trial("box", "obstacle_box_6", 0.35)

        results["part6_3_person_vs_box"] = {
            "person_trial": person_trial,
            "box_trial": box_trial,
        }
        print(
            f"  [PERSON] slowdown started at {person_trial['slowdown_start_edge_dist_m']} m, "
            f"TURN started at {person_trial['turn_enter_edge_dist_m']} m"
        )
        print(
            f"  [BOX]    slowdown started at {box_trial['slowdown_start_edge_dist_m']} m, "
            f"TURN started at {box_trial['turn_enter_edge_dist_m']} m"
        )

        # =========================================================================
        # PART 6.4: FAULT INJECTION (CAMERA BLACK / NOISE + KILL NODE B MID-RUN)
        # =========================================================================
        print("\n=== PART 6.4: FAULT INJECTION (CAMERA COVERED/NOISE & KILL NODE B) ===")
        # 4a: Publish all-black image frames for 1.5s so Node B sees covered camera
        black_msg = RosImage()
        black_msg.height = 240
        black_msg.width = 320
        black_msg.encoding = "rgb8"
        black_msg.step = 320 * 3
        black_msg.data = bytes(240 * 320 * 3)
        t_b = time.monotonic()
        while (time.monotonic() - t_b) < 1.2:
            node.pub_cam_override.publish(black_msg)
            rclpy.spin_once(node, timeout_sec=0.02)
        black_pred = node.latest_class

        # 4b: Publish random high-frequency noise image frames for 1.2s
        noise_arr = np.random.randint(0, 256, (240, 320, 3), dtype=np.uint8)
        noise_msg = RosImage()
        noise_msg.height = 240
        noise_msg.width = 320
        noise_msg.encoding = "rgb8"
        noise_msg.step = 320 * 3
        noise_msg.data = noise_arr.tobytes()
        t_n = time.monotonic()
        while (time.monotonic() - t_n) < 1.2:
            node.pub_cam_override.publish(noise_msg)
            rclpy.spin_once(node, timeout_sec=0.02)
        noise_pred = node.latest_class

        # 4c: Kill Node B mid-run and verify robot continues avoiding obstacles safely (0 collisions)
        subprocess.run(["pkill", "-9", "-f", "classify_obstacle"], check=False)
        set_poses_gz(gz_node, [("xe_tu_hanh", 0.0, 0.0, 0.033, 0.0)])
        min_front_after_kill = 12.0
        t_k = time.monotonic()
        while (time.monotonic() - t_k) < 8.0:
            rclpy.spin_once(node, timeout_sec=0.05)
            min_front_after_kill = min(min_front_after_kill, node.front_edge_dist())
        state_after_kill = node.latest_state

        results["part6_4_fault_injection"] = {
            "black_image_prediction": black_pred,
            "noise_image_prediction": noise_pred,
            "after_node_b_killed_state": state_after_kill,
            "min_front_edge_dist_after_kill_m": round(min_front_after_kill, 3),
            "collision_after_kill": min_front_after_kill < 0.03,
        }
        print("Fault injection results:", json.dumps(results["part6_4_fault_injection"], indent=2))

        # =========================================================================
        # PART 5: SCAN TIMEOUT WATCHDOG TEST (CUT /SCAN FOR 3 SECONDS)
        # =========================================================================
        print("\n=== PART 5: NODE A /SCAN WATCHDOG TEST (3s SCAN DROP) ===")
        os.killpg(os.getpgid(avoid_proc.pid), signal.SIGTERM)
        time.sleep(0.5)

        # Restart avoid_obstacle remapping /scan -> /scan_gated so we can cut /scan cleanly for 3.0s
        park_all_except(None)
        set_poses_gz(gz_node, [("xe_tu_hanh", -1.5, 0.0, 0.033, 0.0)])
        node.scan_forward_enabled = True

        watchdog_log_path = "/tmp/step4_watchdog_avoid.log"
        avoid_wd_proc = subprocess.Popen(
            [
                "ros2",
                "run",
                "xe_tu_hanh",
                "avoid_obstacle",
                "--ros-args",
                "--params-file",
                avoid_config_path,
                "-p",
                "use_sim_time:=true",
                "-r",
                "/scan:=/scan_gated",
            ],
            stdout=open(watchdog_log_path, "w"),
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

        # Reset latest_cmd so we wait for the NEW avoid_wd_proc to publish >= 0.34 m/s
        node.latest_cmd = Twist()
        t_w = time.monotonic()
        while (time.monotonic() - t_w) < 6.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            if float(node.latest_cmd.linear.x) >= 0.34:
                break
        node.spin_for(0.5)
        speed_before_cut = float(node.latest_cmd.linear.x)

        # Cut /scan_gated for 3.0 seconds and measure exact time until /cmd_vel == (0, 0)
        node.scan_forward_enabled = False
        t_cut = time.monotonic()
        stop_latency_sec: Optional[float] = None
        while (time.monotonic() - t_cut) < 3.0:
            rclpy.spin_once(node, timeout_sec=0.01)
            if (
                stop_latency_sec is None
                and abs(node.latest_cmd.linear.x) < 1e-4
                and abs(node.latest_cmd.angular.z) < 1e-4
            ):
                stop_latency_sec = round(time.monotonic() - t_cut, 3)
        state_during_drop = node.latest_state

        # Re-enable /scan_gated and verify recovery
        node.scan_forward_enabled = True
        node.spin_for(1.5)
        speed_after_recovery = float(node.latest_cmd.linear.x)
        state_after_recovery = node.latest_state

        os.killpg(os.getpgid(avoid_wd_proc.pid), signal.SIGTERM)
        time.sleep(0.3)
        with open(watchdog_log_path, "r", encoding="utf-8") as lf:
            wd_logs = [ln.strip() for ln in lf.readlines() if "WATCHDOG" in ln]

        results["part5_scan_watchdog"] = {
            "speed_before_cut_mps": round(speed_before_cut, 3),
            "stop_latency_sec": stop_latency_sec,
            "state_during_drop": state_during_drop,
            "speed_after_recovery_mps": round(speed_after_recovery, 3),
            "state_after_recovery": state_after_recovery,
            "watchdog_logs": wd_logs,
        }
        print("Part 5 Watchdog results:", json.dumps(results["part5_scan_watchdog"], indent=2))

        out_json = os.path.join(pkg_src, "dataset", "step4_verification_results.json")
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(results, jf, indent=2)
        print(f"\nSaved Step 4 verification results to {out_json}")

    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        try:
            os.killpg(os.getpgid(launch_proc.pid), signal.SIGTERM)
        except Exception:
            pass
        subprocess.run(["pkill", "-9", "-f", "[g]z-sim"], check=False)
        subprocess.run(["pkill", "-9", "-f", "parameter_bridge"], check=False)
        subprocess.run(["pkill", "-9", "-f", "avoid_obstacle"], check=False)
        subprocess.run(["pkill", "-9", "-f", "classify_obstacle"], check=False)


if __name__ == "__main__":
    main()
