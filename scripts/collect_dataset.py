#!/usr/bin/env python3
"""Collect dataset of 5 obstacle classes (none, box, cylinder, person, vehicle) in Gazebo Sim 10.5."""

import argparse
import csv
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image as PILImage, ImageDraw
import yaml

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image as RosImage

import gz.transport
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.pose_v_pb2 import Pose_V

# Allow importing gen_world from the same scripts directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gen_world import (  # noqa: E402
    PANTS_COLORS,
    TEST_UNSEEN_COLORS,
    TRAIN_COLORS,
    make_box_xml,
    make_cylinder_xml,
    make_person_xml,
    make_vehicle_xml,
)


# Full-spectrum training palette (includes golden-brown pillar color, oranges, browns, yellows,
# wall/floor greys, greens, cyans, blues, purples, reds) so CNN cannot use color as a shortcut.
FULL_SPECTRUM_TRAIN_COLORS: List[Tuple[str, str]] = [
    ("0.75 0.55 0.25 1", "0.75 0.55 0.25 1"),  # golden-brown (room pillar color)
    ("0.88 0.50 0.14 1", "0.88 0.50 0.14 1"),  # vibrant orange
    ("0.52 0.36 0.18 1", "0.52 0.36 0.18 1"),  # warm brown
    ("0.86 0.78 0.18 1", "0.86 0.78 0.18 1"),  # amber yellow
    ("0.66 0.68 0.22 1", "0.66 0.68 0.22 1"),  # olive yellow-green
    ("0.50 0.50 0.55 1", "0.50 0.50 0.55 1"),  # wall grey
    ("0.74 0.74 0.75 1", "0.74 0.74 0.75 1"),  # floor light grey
    ("0.62 0.62 0.66 1", "0.62 0.62 0.66 1"),  # medium neutral grey
    ("0.32 0.33 0.36 1", "0.32 0.33 0.36 1"),  # dark charcoal grey
    ("0.25 0.65 0.35 1", "0.25 0.65 0.35 1"),  # green
    ("0.38 0.72 0.25 1", "0.38 0.72 0.25 1"),  # lime green
    ("0.16 0.48 0.36 1", "0.16 0.48 0.36 1"),  # forest green
    ("0.20 0.68 0.68 1", "0.20 0.68 0.68 1"),  # teal
    ("0.12 0.44 0.56 1", "0.12 0.44 0.56 1"),  # deep cyan
    ("0.30 0.50 0.75 1", "0.30 0.50 0.75 1"),  # sky blue
    ("0.22 0.32 0.70 1", "0.22 0.32 0.70 1"),  # royal blue
    ("0.65 0.35 0.65 1", "0.65 0.35 0.65 1"),  # purple
    ("0.46 0.22 0.68 1", "0.46 0.22 0.68 1"),  # deep violet
    ("0.75 0.30 0.30 1", "0.75 0.30 0.30 1"),  # red
    ("0.80 0.24 0.48 1", "0.80 0.24 0.48 1"),  # crimson rose
]

# Dev holdout colors (used in dataset_holdout2024, now treated strictly as DEV set)
HOLDOUT_COLORS: List[Tuple[str, str]] = [
    ("0.90 0.55 0.12 1", "0.90 0.55 0.12 1"),  # orange
    ("0.55 0.40 0.20 1", "0.55 0.40 0.20 1"),  # brown
    ("0.85 0.80 0.20 1", "0.85 0.80 0.20 1"),  # mustard yellow
    ("0.45 0.20 0.70 1", "0.45 0.20 0.70 1"),  # violet
    ("0.10 0.45 0.55 1", "0.10 0.45 0.55 1"),  # dark cyan
    ("0.60 0.60 0.65 1", "0.60 0.60 0.65 1"),  # grey
]

# Strictly unseen final test colors reserved ONLY for seed=3033 final evaluation
FINAL_TEST_3033_COLORS: List[Tuple[str, str]] = [
    ("0.70 0.34 0.21 1", "0.70 0.34 0.21 1"),  # terracotta rust
    ("0.77 0.67 0.47 1", "0.77 0.67 0.47 1"),  # warm sand khaki
    ("0.31 0.77 0.57 1", "0.31 0.77 0.57 1"),  # seafoam mint
    ("0.17 0.27 0.81 1", "0.17 0.27 0.81 1"),  # cobalt blue
    ("0.53 0.17 0.39 1", "0.53 0.17 0.39 1"),  # burgundy plum
    ("0.56 0.53 0.48 1", "0.56 0.53 0.48 1"),  # warm stone grey
    ("0.81 0.61 0.16 1", "0.81 0.61 0.16 1"),  # ochre gold
    ("0.43 0.53 0.61 1", "0.43 0.53 0.61 1"),  # steel blue-grey
]


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def build_collection_world_sdf(
    train_variants: Dict[str, List[Dict[str, Any]]],
    test_variants: Dict[str, List[Dict[str, Any]]],
    render_engine: str = "ogre2",
) -> str:
    """Build a dedicated collection world matching room.sdf lighting, walls, and floor."""
    models_xml_list: List[str] = []

    # Add 2 golden-brown room pillars (parked outside initially) for 'none' and background variety
    for p_idx, radius in enumerate([0.22, 0.26], start=1):
        px = 45.0 + p_idx * 3.0
        py = 45.0
        height = 0.60
        models_xml_list.append(
            f"""
    <model name="bg_pillar_{p_idx}">
      <static>true</static>
      <pose>{px} {py} -10.0 0 0 0</pose>
      <link name="link">
        <visual name="visual">
          <geometry>
            <cylinder>
              <radius>{radius}</radius>
              <length>{height}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.75 0.55 0.25 1</ambient>
            <diffuse>0.75 0.55 0.25 1</diffuse>
          </material>
        </visual>
      </link>
    </model>"""
        )

    for split_dict in (train_variants, test_variants):
        for cls_name, var_list in split_dict.items():
            for v in var_list:
                models_xml_list.append(v["xml"])

    all_models_xml = "\n".join(models_xml_list)

    return f"""<?xml version="1.0" ?>
<sdf version="1.10">
  <world name="room_world">
    <physics name="2ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>0.0</real_time_factor>
    </physics>

    <plugin
      filename="gz-sim-physics-system"
      name="gz::sim::systems::Physics">
    </plugin>
    <plugin
      filename="gz-sim-user-commands-system"
      name="gz::sim::systems::UserCommands">
    </plugin>
    <plugin
      filename="gz-sim-scene-broadcaster-system"
      name="gz::sim::systems::SceneBroadcaster">
    </plugin>
    <plugin
      filename="gz-sim-sensors-system"
      name="gz::sim::systems::Sensors">
      <render_engine>{render_engine}</render_engine>
    </plugin>

    <scene>
      <ambient>0.6 0.6 0.6 1</ambient>
      <background>0.8 0.8 0.8 1</background>
      <shadows>false</shadows>
    </scene>

    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.1 0.1 0.1 1</specular>
      <attenuation>
        <range>100</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.3 0.2 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>10 10</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.75 0.75 0.75 1</ambient>
            <diffuse>0.75 0.75 0.75 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <model name="room_walls">
      <static>true</static>
      <link name="wall_north">
        <pose>0 4.0 0.4 0 0 0</pose>
        <visual name="visual">
          <geometry><box><size>8.15 0.15 0.8</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>
      <link name="wall_south">
        <pose>0 -4.0 0.4 0 0 0</pose>
        <visual name="visual">
          <geometry><box><size>8.15 0.15 0.8</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>
      <link name="wall_east">
        <pose>4.0 0 0.4 0 0 0</pose>
        <visual name="visual">
          <geometry><box><size>0.15 8.15 0.8</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>
      <link name="wall_west">
        <pose>-4.0 0 0.4 0 0 0</pose>
        <visual name="visual">
          <geometry><box><size>0.15 8.15 0.8</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>
    </model>

    <!-- Static camera rig with exact same camera height/FOV/offset as xe_tu_hanh -->
    <model name="camera_rig">
      <static>true</static>
      <pose>0 0 0.033 0 0 0</pose>
      <link name="camera_link">
        <pose>0.15 0.0 0.075 0 0 0</pose>
        <sensor name="front_camera" type="camera">
          <pose>0 0 0 0 0 0</pose>
          <topic>/camera/image_raw</topic>
          <update_rate>30</update_rate>
          <frame_id>camera_link</frame_id>
          <always_on>true</always_on>
          <visualize>false</visualize>
          <camera>
            <horizontal_fov>1.04719755</horizontal_fov>
            <image>
              <width>320</width>
              <height>240</height>
              <format>R8G8B8</format>
            </image>
            <clip>
              <near>0.05</near>
              <far>20.0</far>
            </clip>
          </camera>
        </sensor>
      </link>
    </model>
{all_models_xml}
  </world>
</sdf>
"""


def create_variants(
    prefix: str,
    colors: List[Tuple[str, str]],
    seed: int,
    num_variants_per_class: int,
    park_x_base: float,
    scale_lo: float = 0.85,
    scale_hi: float = 1.15,
    shuffle_per_class: bool = False,
    rgb_jitter: float = 0.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Create SDF variants for box, cylinder, person, vehicle with diverse sizes and colors."""
    rng = random.Random(seed)
    variants: Dict[str, List[Dict[str, Any]]] = {
        "box": [],
        "cylinder": [],
        "person": [],
        "vehicle": [],
    }
    diverse_pants = list(PANTS_COLORS) + [
        "0.42 0.42 0.46 1",
        "0.55 0.45 0.32 1",
        "0.22 0.35 0.52 1",
        "0.35 0.22 0.38 1",
    ]
    park_idx = 0
    for cls_name in ["box", "cylinder", "person", "vehicle"]:
        cls_colors = list(colors)
        if shuffle_per_class:
            rng.shuffle(cls_colors)
        for v_idx in range(num_variants_per_class):
            name = f"{prefix}_{cls_name}_{v_idx}"
            base_amb, _ = cls_colors[v_idx % len(cls_colors)]
            if rgb_jitter > 0.0:
                parts = [float(x) for x in base_amb.split()[:3]]
                j_parts = [max(0.08, min(0.95, c + rng.uniform(-rgb_jitter, rgb_jitter))) for c in parts]
                amb = f"{j_parts[0]:.3f} {j_parts[1]:.3f} {j_parts[2]:.3f} 1"
                diff = amb
            else:
                amb, diff = cls_colors[v_idx % len(cls_colors)]
            px = park_x_base + (park_idx % 10) * 3.0
            py = 45.0 + (park_idx // 10) * 3.0
            park_idx += 1

            s1 = round(rng.uniform(scale_lo, scale_hi), 3)
            s2 = round(rng.uniform(scale_lo, scale_hi), 3)
            s3 = round(rng.uniform(scale_lo, scale_hi), 3)

            if cls_name == "box":
                sx = round(0.42 * s1, 3)
                sy = round(0.35 * s2, 3)
                h = round(0.50 * s3, 3)
                xml = make_box_xml(name, px, py, 0.0, sx, sy, h, amb, diff)
                xml = xml.replace(f"<pose>{px} {py} {h / 2.0:.3f}", f"<pose>{px} {py} -10.0")
                z_ground = round(h / 2.0, 3)
            elif cls_name == "cylinder":
                r = round(0.22 * s1, 3)
                # Include taller cylinders up to 0.60m so room pillars (0.60m) are covered as cylinders
                h_scale = max(s2, rng.uniform(scale_lo, max(scale_hi, 1.20)))
                h = round(0.50 * h_scale, 3)
                xml = make_cylinder_xml(name, px, py, r, h, amb, diff)
                xml = xml.replace(f"<pose>{px} {py} {h / 2.0:.3f}", f"<pose>{px} {py} -10.0")
                z_ground = round(h / 2.0, 3)
            elif cls_name == "person":
                pants = rng.choice(diverse_pants) if shuffle_per_class else PANTS_COLORS[v_idx % len(PANTS_COLORS)]
                xml = make_person_xml(
                    name, px, py, 0.0, scale_r=s1, scale_z=s2, amb=amb, diff=diff, pants_color=pants
                )
                xml = xml.replace(f"<pose>{px} {py} 0.0", f"<pose>{px} {py} -10.0")
                z_ground = 0.0
            else:  # vehicle
                xml = make_vehicle_xml(
                    name, px, py, 0.0, scale_x=s1, scale_y=s2, scale_z=s3, amb=amb, diff=diff
                )
                xml = xml.replace(f"<pose>{px} {py} 0.0", f"<pose>{px} {py} -10.0")
                z_ground = 0.0

            variants[cls_name].append(
                {
                    "name": name,
                    "class": cls_name,
                    "park_x": px,
                    "park_y": py,
                    "z_ground": z_ground,
                    "color": amb,
                    "scales": (s1, s2, s3),
                    "xml": xml,
                }
            )
    return variants


class CameraCollectorNode(Node):
    def __init__(self) -> None:
        super().__init__("camera_collector_node")
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_stamp: float = -1.0
        self.frame_seq: int = 0
        self.sub = self.create_subscription(RosImage, "/camera/image_raw", self._img_cb, 10)

    def _img_cb(self, msg: RosImage) -> None:
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3).copy()
        self.latest_frame = arr
        self.latest_stamp = stamp
        self.frame_seq += 1

    def wait_for_first_frame(self, timeout_sec: float = 20.0) -> bool:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.latest_frame is not None and self.latest_stamp > 0.0:
                return True
        return False

    def wait_for_new_frames(self, min_new_frames: int = 2, timeout_sec: float = 5.0) -> np.ndarray:
        """Wait for at least `min_new_frames` frames with strictly increasing stamp > current stamp."""
        # Drain any pending callbacks in queue right now so we record the post-set_pose baseline stamp
        rclpy.spin_once(self, timeout_sec=0.005)
        ref_stamp = self.latest_stamp
        counted = 0
        t0 = time.monotonic()
        while counted < min_new_frames and (time.monotonic() - t0) < timeout_sec:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.latest_stamp > ref_stamp:
                ref_stamp = self.latest_stamp
                counted += 1
        if self.latest_frame is None:
            raise RuntimeError("No camera frame available")
        return self.latest_frame.copy()


def sample_camera_and_object_pose(
    rng: random.Random,
    min_dist: float,
    max_dist: float,
    fov_rad: float,
    max_fov_frac: float,
) -> Tuple[float, float, float, float, float, float, float, float]:
    """Sample a robot pose inside the room and an object pose in front of the camera inside the walls."""
    for _ in range(200):
        rx = rng.uniform(-2.4, 2.4)
        ry = rng.uniform(-2.4, 2.4)
        ryaw = rng.uniform(-math.pi, math.pi)
        dist = rng.uniform(min_dist, max_dist)

        # Keep wider objects well inside the 60-deg FOV at close range
        eff_frac = max_fov_frac if dist >= 1.15 else (max_fov_frac * 0.55)
        max_alpha = 0.5 * fov_rad * eff_frac
        alpha = rng.uniform(-max_alpha, max_alpha)

        # Object position relative to robot base_link (camera is at +0.15m forward)
        cam_x = rx + 0.15 * math.cos(ryaw)
        cam_y = ry + 0.15 * math.sin(ryaw)
        cam_dist = max(0.38, dist - 0.15)
        ray_ang = ryaw + alpha
        ox = cam_x + cam_dist * math.cos(ray_ang)
        oy = cam_y + cam_dist * math.sin(ray_ang)
        oyaw = rng.uniform(-math.pi, math.pi)

        if abs(ox) <= 3.35 and abs(oy) <= 3.35:
            return rx, ry, ryaw, ox, oy, oyaw, dist, alpha

    # Fallback: robot at origin looking along +X
    dist = rng.uniform(min_dist, max_dist)
    alpha = rng.uniform(-0.20, 0.20)
    ox = 0.15 + (dist - 0.15) * math.cos(alpha)
    oy = (dist - 0.15) * math.sin(alpha)
    oyaw = rng.uniform(-math.pi, math.pi)
    return 0.0, 0.0, 0.0, ox, oy, oyaw, dist, alpha


def build_montage(
    montage_samples: Dict[str, List[Tuple[np.ndarray, float]]],
    classes: List[str],
    out_path: str,
    cols: int = 12,
    tile_size: int = 80,
) -> None:
    """Create dataset/preview_montage.png with `cols` images per class row."""
    rows = len(classes)
    label_w = 110
    pad = 6
    header_h = 30
    width = label_w + cols * (tile_size + pad) + pad
    height = header_h + rows * (tile_size + 22 + pad) + pad

    canvas = PILImage.new("RGB", (width, height), color=(28, 30, 36))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "Preview Montage - Step 4 Dataset (12 samples/class)", fill=(240, 240, 240))

    for r_idx, cls_name in enumerate(classes):
        y0 = header_h + r_idx * (tile_size + 22 + pad)
        draw.text((10, y0 + tile_size // 2 - 6), f"{cls_name.upper()}", fill=(255, 220, 120))
        items = montage_samples.get(cls_name, [])[:cols]
        for c_idx, (img_arr, dist) in enumerate(items):
            x0 = label_w + c_idx * (tile_size + pad)
            pil_tile = PILImage.fromarray(img_arr).resize((tile_size, tile_size), PILImage.Resampling.BILINEAR)
            canvas.paste(pil_tile, (x0, y0))
            caption = f"d={dist:.1f}m" if dist > 0 else "bg/wall"
            draw.text((x0 + 4, y0 + tile_size + 3), caption, fill=(200, 210, 220))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect obstacle classification dataset in Gazebo Sim")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(SCRIPT_DIR, "..", "config", "cnn_params.yaml"),
        help="Path to cnn_params.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(SCRIPT_DIR, "..", "dataset"),
        help="Output dataset directory",
    )
    parser.add_argument("--test-only", action="store_true", help="Collect ONLY a fresh test split (no train/val)")
    parser.add_argument("--test-seed", type=int, default=None, help="Override test seed")
    parser.add_argument("--test-samples", type=int, default=None, help="Override test samples per class")
    parser.add_argument(
        "--holdout-colors", action="store_true", help="Use HOLDOUT_COLORS + wider size range (0.80-1.20) for dev set"
    )
    parser.add_argument(
        "--final-test-3033",
        action="store_true",
        help="Use FINAL_TEST_3033_COLORS + size range (0.78-1.22) for final test evaluation",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_all = yaml.safe_load(f)
    raw_ds = cfg_all["dataset_and_training"]
    cfg = raw_ds.get("ros__parameters", raw_ds)

    img_size = int(cfg["image_size"])
    classes: List[str] = list(cfg["classes"])
    n_train_val = int(cfg["train_val_samples_per_class"])
    val_ratio = float(cfg["val_ratio"])
    n_test = int(cfg["test_samples_per_class"])
    n_raw_save = int(cfg.get("raw_samples_to_save_per_class", 5))
    min_dist = float(cfg["min_distance_m"])
    max_dist = float(cfg["max_distance_m"])
    fov_rad = float(cfg["camera_fov_rad"])
    max_fov_frac = float(cfg["max_fov_fraction"])
    wait_frames = int(cfg["wait_new_frames_after_set_pose"])
    train_seed = int(cfg["train_seed"])
    test_seed = int(cfg["test_seed"])
    if args.test_seed is not None:
        test_seed = int(args.test_seed)
    if args.test_samples is not None:
        n_test = int(args.test_samples)

    out_dir = os.path.abspath(args.output_dir)
    for sub in ["train", "val", "test", "raw_samples"]:
        for c in classes:
            os.makedirs(os.path.join(out_dir, sub, c), exist_ok=True)

    # Create train variants (20 per class across full color spectrum, independent per class)
    train_variants = create_variants(
        "tr",
        FULL_SPECTRUM_TRAIN_COLORS,
        seed=train_seed,
        num_variants_per_class=20,
        park_x_base=40.0,
        scale_lo=0.83,
        scale_hi=1.18,
        shuffle_per_class=True,
        rgb_jitter=0.035,
    )
    test_colors = TEST_UNSEEN_COLORS + TRAIN_COLORS[:4]
    if args.final_test_3033:
        test_variants = create_variants(
            "te",
            FINAL_TEST_3033_COLORS,
            seed=test_seed,
            num_variants_per_class=8,
            park_x_base=110.0,
            scale_lo=0.78,
            scale_hi=1.22,
            shuffle_per_class=True,
        )
    elif args.holdout_colors:
        test_variants = create_variants(
            "te", HOLDOUT_COLORS, seed=test_seed, num_variants_per_class=6, park_x_base=110.0,
            scale_lo=0.80, scale_hi=1.20,
        )
    else:
        test_variants = create_variants("te", test_colors, seed=test_seed, num_variants_per_class=6, park_x_base=110.0)

    world_sdf_path = "/tmp/collect_dataset_world.sdf"
    with open(world_sdf_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_collection_world_sdf(train_variants, test_variants))

    # Clean up any leftover processes before launching collection world
    subprocess.run(["pkill", "-9", "-f", "[g]z-sim"], check=False)
    subprocess.run(["pkill", "-9", "-f", "parameter_bridge"], check=False)
    time.sleep(1.0)

    gz_proc = subprocess.Popen(
        ["gz", "sim", "-s", "-r", world_sdf_path],
        stdout=open("/tmp/gz_collect.log", "w"),
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    bridge_proc = subprocess.Popen(
        [
            "ros2",
            "run",
            "ros_gz_bridge",
            "parameter_bridge",
            "/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image",
        ],
        stdout=open("/tmp/bridge_collect.log", "w"),
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )

    rclpy.init()
    cam_node = CameraCollectorNode()
    gz_node = gz.transport.Node()

    try:
        print("Waiting for /camera/image_raw stream from Gazebo...")
        if not cam_node.wait_for_first_frame(timeout_sec=25.0):
            raise RuntimeError("Timed out waiting for /camera/image_raw")
        print(f"Camera stream active (first stamp={cam_node.latest_stamp:.3f}s). Starting collection...")

        active_entity: Optional[Dict[str, Any]] = None
        active_pillars_in_room = False

        def set_scene_poses(
            rx: float,
            ry: float,
            ryaw: float,
            target_var: Optional[Dict[str, Any]],
            ox: float = 0.0,
            oy: float = 0.0,
            oyaw: float = 0.0,
            show_pillars: bool = False,
            pillar_poses: Optional[List[Tuple[float, float]]] = None,
        ) -> None:
            nonlocal active_entity, active_pillars_in_room
            req_v = Pose_V()

            # 1. Camera rig pose
            p_cam = req_v.pose.add()
            p_cam.name = "camera_rig"
            p_cam.position.x = rx
            p_cam.position.y = ry
            p_cam.position.z = 0.033
            qx, qy, qz, qw = yaw_to_quat(ryaw)
            p_cam.orientation.x = qx
            p_cam.orientation.y = qy
            p_cam.orientation.z = qz
            p_cam.orientation.w = qw

            # 2. Park previous active entity if different
            if active_entity is not None and (target_var is None or active_entity["name"] != target_var["name"]):
                p_old = req_v.pose.add()
                p_old.name = active_entity["name"]
                p_old.position.x = active_entity["park_x"]
                p_old.position.y = active_entity["park_y"]
                p_old.position.z = -10.0
                p_old.orientation.w = 1.0

            # 3. Place new target entity
            if target_var is not None:
                p_new = req_v.pose.add()
                p_new.name = target_var["name"]
                p_new.position.x = ox
                p_new.position.y = oy
                p_new.position.z = target_var["z_ground"]
                oqx, oqy, oqz, oqw = yaw_to_quat(oyaw)
                p_new.orientation.x = oqx
                p_new.orientation.y = oqy
                p_new.orientation.z = oqz
                p_new.orientation.w = oqw
            active_entity = target_var

            # 4. Background pillars (for 'none' class looking at pillars/walls)
            if show_pillars and pillar_poses:
                for idx, (px, py) in enumerate(pillar_poses, start=1):
                    pp = req_v.pose.add()
                    pp.name = f"bg_pillar_{idx}"
                    pp.position.x = px
                    pp.position.y = py
                    pp.position.z = 0.30
                    pp.orientation.w = 1.0
                active_pillars_in_room = True
            elif active_pillars_in_room:
                for idx in (1, 2):
                    pp = req_v.pose.add()
                    pp.name = f"bg_pillar_{idx}"
                    pp.position.x = 45.0 + idx * 3.0
                    pp.position.y = 45.0
                    pp.position.z = -10.0
                    pp.orientation.w = 1.0
                active_pillars_in_room = False

            res, rep = gz_node.request("/world/room_world/set_pose_vector", req_v, Pose_V, Boolean, 2000)
            if not res or not rep.data:
                raise RuntimeError("set_pose_vector service call failed")

        montage_samples: Dict[str, List[Tuple[np.ndarray, float]]] = {c: [] for c in classes}
        raw_saved_counts: Dict[str, int] = {c: 0 for c in classes}

        def collect_split(
            split_Mode: str,
            samples_per_class: int,
            seed_val: int,
            variants_dict: Dict[str, List[Dict[str, Any]]],
        ) -> Tuple[List[Dict[str, Any]], float]:
            rng = random.Random(seed_val)
            records: List[Dict[str, Any]] = []
            t_start = time.perf_counter()
            total_target = samples_per_class * len(classes)
            done_count = 0

            for cls_idx, cls_name in enumerate(classes):
                for s_idx in range(samples_per_class):
                    if cls_name == "none":
                        rx = rng.uniform(-3.1, 3.1)
                        ry = rng.uniform(-3.1, 3.1)
                        ryaw = rng.uniform(-math.pi, math.pi)
                        # Rule (Step 5 Part 0): 'none' consists ONLY of walls, floor, room corners, and open space.
                        # Room pillars (bg_pillar) are real cylindrical obstacles and are NEVER labeled 'none'.
                        set_scene_poses(rx, ry, ryaw, None, show_pillars=False, pillar_poses=[])
                        dist_val, alpha_val, oyaw_val, var_name = 0.0, 0.0, 0.0, "none_room"
                    else:
                        v_list = variants_dict[cls_name]
                        var_info = v_list[s_idx % len(v_list)]
                        rx, ry, ryaw, ox, oy, oyaw, dist_val, alpha_val = sample_camera_and_object_pose(
                            rng, min_dist, max_dist, fov_rad, max_fov_frac
                        )
                        oyaw_val = oyaw
                        var_name = var_info["name"]
                        set_scene_poses(rx, ry, ryaw, var_info, ox, oy, oyaw, show_pillars=False)

                    raw_rgb = cam_node.wait_for_new_frames(min_new_frames=wait_frames)
                    pil_raw = PILImage.fromarray(raw_rgb)
                    pil_resized = pil_raw.resize((img_size, img_size), PILImage.Resampling.BILINEAR)

                    if split_Mode == "train_val":
                        n_val_cls = int(round(samples_per_class * val_ratio))
                        sub_split = "val" if s_idx >= (samples_per_class - n_val_cls) else "train"
                    else:
                        sub_split = "test"

                    fname = f"{cls_name}_{s_idx:04d}.png"
                    rel_path = os.path.join(sub_split, cls_name, fname)
                    full_path = os.path.join(out_dir, rel_path)
                    pil_resized.save(full_path)

                    if raw_saved_counts[cls_name] < n_raw_save:
                        raw_path = os.path.join(out_dir, "raw_samples", cls_name, f"raw_{cls_name}_{s_idx:04d}.png")
                        pil_raw.save(raw_path)
                        raw_saved_counts[cls_name] += 1

                    if len(montage_samples[cls_name]) < 12 and (s_idx % max(1, samples_per_class // 15) == 0):
                        montage_samples[cls_name].append(( np.array(pil_resized), dist_val ))

                    records.append(
                        {
                            "split": sub_split,
                            "filepath": rel_path,
                            "label": cls_name,
                            "class_idx": cls_idx,
                            "distance_m": round(dist_val, 3),
                            "alpha_rad": round(alpha_val, 3),
                            "yaw_rad": round(oyaw_val, 3),
                            "variant": var_name,
                        }
                    )
                    done_count += 1
                    if done_count % 100 == 0 or done_count == total_target:
                        elapsed = time.perf_counter() - t_start
                        rate = done_count / max(1e-6, elapsed)
                        print(f"  [{split_Mode}] {done_count}/{total_target} images ({rate:.1f} img/s)")

            return records, (time.perf_counter() - t_start)

        if args.test_only:
            tv_records, tv_time = [], 0.0
        else:
            print(f"=== Collecting Train/Val split ({n_train_val}/class, seed={train_seed}) ===")
            tv_records, tv_time = collect_split("train_val", n_train_val, train_seed, train_variants)

        print(f"=== Collecting Independent Test split ({n_test}/class, seed={test_seed}) ===")
        test_records, test_time = collect_split("test", n_test, test_seed, test_variants)

        all_records = tv_records + test_records
        for sp in (["test"] if args.test_only else ["train", "val", "test"]):
            sp_rows = [r for r in all_records if r["split"] == sp]
            csv_path = os.path.join(out_dir, f"{sp}_labels.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as cf:
                writer = csv.DictWriter(
                    cf,
                    fieldnames=["filepath", "label", "class_idx", "distance_m", "alpha_rad", "yaw_rad", "variant"],
                )
                writer.writeheader()
                for r in sp_rows:
                    row_copy = {k: v for k, v in r.items() if k != "split"}
                    writer.writerow(row_copy)

        montage_path = os.path.join(out_dir, "preview_montage.png")
        build_montage(montage_samples, classes, montage_path, cols=12, tile_size=80)

        total_time = tv_time + test_time
        total_imgs = len(all_records)
        stats = {
            "image_size": [img_size, img_size],
            "raw_size": [320, 240],
            "classes": classes,
            "counts": {
                sp: {c: sum(1 for r in all_records if r["split"] == sp and r["label"] == c) for c in classes}
                for sp in ["train", "val", "test"]
            },
            "total_images": total_imgs,
            "train_val_time_sec": round(tv_time, 2),
            "test_time_sec": round(test_time, 2),
            "total_time_sec": round(total_time, 2),
            "images_per_sec": round(total_imgs / max(1e-6, total_time), 2),
            "preview_montage_path": os.path.relpath(montage_path, os.path.dirname(out_dir)),
        }
        stats_path = os.path.join(out_dir, "collection_stats.json")
        with open(stats_path, "w", encoding="utf-8") as sf:
            json.dump(stats, sf, indent=2)

        print("=== DATASET COLLECTION COMPLETE ===")
        print(json.dumps(stats, indent=2))

    finally:
        cam_node.destroy_node()
        rclpy.shutdown()
        for proc in (bridge_proc, gz_proc):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass
        subprocess.run(["pkill", "-9", "-f", "[g]z-sim"], check=False)
        subprocess.run(["pkill", "-9", "-f", "parameter_bridge"], check=False)


if __name__ == "__main__":
    main()
