#!/usr/bin/env python3
"""Generate deterministic Gazebo SDF room world (~8x8m) from a random seed."""

import argparse
import math
import os
import random
from typing import Dict, List, Optional, Tuple

# Default 4 colors used in the base world (and training set)
TRAIN_COLORS: List[Tuple[str, str]] = [
    ("0.25 0.65 0.35 1", "0.25 0.65 0.35 1"),  # green
    ("0.75 0.30 0.30 1", "0.75 0.30 0.30 1"),  # red
    ("0.30 0.50 0.75 1", "0.30 0.50 0.75 1"),  # blue
    ("0.65 0.35 0.65 1", "0.65 0.35 0.65 1"),  # purple
    ("0.20 0.68 0.68 1", "0.20 0.68 0.68 1"),  # teal
]

# Unseen color variants reserved for out-of-distribution test evaluation
TEST_UNSEEN_COLORS: List[Tuple[str, str]] = [
    ("0.78 0.22 0.48 1", "0.78 0.22 0.48 1"),  # crimson rose
    ("0.38 0.72 0.25 1", "0.38 0.72 0.25 1"),  # lime olive
]

PANTS_COLORS: List[str] = [
    "0.18 0.22 0.32 1",
    "0.22 0.22 0.24 1",
    "0.28 0.20 0.15 1",
    "0.15 0.28 0.25 1",
]


def make_box_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    sx: float,
    sy: float,
    height: float,
    amb: str,
    diff: str,
) -> str:
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {height / 2.0:.3f} 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <box>
              <size>{sx} {sy} {height}</size>
            </box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box>
              <size>{sx} {sy} {height}</size>
            </box>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
      </link>
    </model>"""


def make_cylinder_xml(
    name: str,
    x: float,
    y: float,
    radius: float,
    height: float,
    amb: str,
    diff: str,
) -> str:
    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} {height / 2.0:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <cylinder>
              <radius>{radius}</radius>
              <length>{height}</length>
            </cylinder>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <cylinder>
              <radius>{radius}</radius>
              <length>{height}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
      </link>
    </model>"""


def make_person_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    scale_r: float = 1.0,
    scale_z: float = 1.0,
    amb: str = "0.25 0.65 0.35 1",
    diff: str = "0.25 0.65 0.35 1",
    pants_color: str = "0.18 0.22 0.32 1",
) -> str:
    """Create a person model (~0.35m torso diameter x ~1.0m body + spherical head + 2 legs)."""
    torso_r = round(0.175 * scale_r, 3)
    torso_len = round(0.58 * scale_z, 3)
    leg_r = round(0.072 * scale_r, 3)
    leg_len = round(0.42 * scale_z, 3)
    leg_y = round(0.082 * scale_r, 3)
    leg_z = round(leg_len / 2.0, 3)
    belt_z = round(leg_len, 3)
    belt_len = round(0.05 * scale_z, 3)
    torso_z = round(leg_len + torso_len / 2.0, 3)
    head_r = round(0.125 * scale_r, 3)
    head_z = round(leg_len + torso_len + head_r * 0.95, 3)
    arm_r = round(0.045 * scale_r, 3)
    arm_len = round(0.50 * scale_z, 3)
    arm_y = round(torso_r + arm_r * 0.85, 3)
    arm_z = round(leg_len + torso_len * 0.52, 3)
    shoe_x = round(0.16 * scale_r, 3)
    shoe_y = round(0.095 * scale_r, 3)
    shoe_z = round(0.05 * scale_z, 3)
    total_h = round(head_z + head_r, 3)
    col_r = round(max(torso_r + arm_r, 0.20 * scale_r), 3)

    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} 0.0 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision">
          <pose>0 0 {total_h / 2.0:.3f} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{col_r}</radius>
              <length>{total_h}</length>
            </cylinder>
          </geometry>
        </collision>
        <visual name="left_leg">
          <pose>0 {leg_y} {leg_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{leg_r}</radius>
              <length>{leg_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{pants_color}</ambient>
            <diffuse>{pants_color}</diffuse>
          </material>
        </visual>
        <visual name="right_leg">
          <pose>0 {-leg_y} {leg_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{leg_r}</radius>
              <length>{leg_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{pants_color}</ambient>
            <diffuse>{pants_color}</diffuse>
          </material>
        </visual>
        <visual name="left_shoe">
          <pose>0.02 {leg_y} {shoe_z / 2.0:.3f} 0 0 0</pose>
          <geometry>
            <box>
              <size>{shoe_x} {shoe_y} {shoe_z}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.12 1</ambient>
            <diffuse>0.12 0.12 0.12 1</diffuse>
          </material>
        </visual>
        <visual name="right_shoe">
          <pose>0.02 {-leg_y} {shoe_z / 2.0:.3f} 0 0 0</pose>
          <geometry>
            <box>
              <size>{shoe_x} {shoe_y} {shoe_z}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.12 1</ambient>
            <diffuse>0.12 0.12 0.12 1</diffuse>
          </material>
        </visual>
        <visual name="belt">
          <pose>0 0 {belt_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{round(torso_r * 1.02, 3)}</radius>
              <length>{belt_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.12 1</ambient>
            <diffuse>0.12 0.12 0.12 1</diffuse>
          </material>
        </visual>
        <visual name="torso">
          <pose>0 0 {torso_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{torso_r}</radius>
              <length>{torso_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
        <visual name="left_arm">
          <pose>0 {arm_y} {arm_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{arm_r}</radius>
              <length>{arm_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
        <visual name="right_arm">
          <pose>0 {-arm_y} {arm_z} 0 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{arm_r}</radius>
              <length>{arm_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
        <visual name="head">
          <pose>0 0 {head_z} 0 0 0</pose>
          <geometry>
            <sphere>
              <radius>{head_r}</radius>
            </sphere>
          </geometry>
          <material>
            <ambient>0.92 0.76 0.62 1</ambient>
            <diffuse>0.92 0.76 0.62 1</diffuse>
          </material>
        </visual>
      </link>
    </model>"""


def make_vehicle_xml(
    name: str,
    x: float,
    y: float,
    yaw: float,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    scale_z: float = 1.0,
    amb: str = "0.30 0.50 0.75 1",
    diff: str = "0.30 0.50 0.75 1",
) -> str:
    """Create a vehicle model (~0.90 x 0.45 x 0.35m low box + cabin + 4 horizontal cylinder wheels)."""
    lx = round(0.90 * scale_x, 3)
    ly = round(0.45 * scale_y, 3)
    total_h = round(0.35 * scale_z, 3)
    wheel_r = round(0.09 * scale_z, 3)
    wheel_len = round(0.065 * scale_y, 3)
    hub_r = round(0.05 * scale_z, 3)
    hub_len = round(0.072 * scale_y, 3)
    chassis_h = round(0.18 * scale_z, 3)
    chassis_z = round(0.04 * scale_z + chassis_h / 2.0, 3)
    cabin_lx = round(0.48 * scale_x, 3)
    cabin_ly = round(0.40 * scale_y, 3)
    cabin_h = round(0.13 * scale_z, 3)
    cabin_z = round(0.04 * scale_z + chassis_h + cabin_h / 2.0, 3)
    win_lx = round(0.50 * scale_x, 3)
    win_ly = round(0.415 * scale_y, 3)
    win_h = round(0.075 * scale_z, 3)
    wx = round(0.27 * scale_x, 3)
    wy = round(ly / 2.0 + wheel_len * 0.35, 3)
    wz = wheel_r

    return f"""
    <model name="{name}">
      <static>true</static>
      <pose>{x} {y} 0.0 0 0 {yaw}</pose>
      <link name="link">
        <collision name="collision">
          <pose>0 0 {total_h / 2.0:.3f} 0 0 0</pose>
          <geometry>
            <box>
              <size>{lx} {round(ly + wheel_len, 3)} {total_h}</size>
            </box>
          </geometry>
        </collision>
        <visual name="chassis">
          <pose>0 0 {chassis_z} 0 0 0</pose>
          <geometry>
            <box>
              <size>{lx} {ly} {chassis_h}</size>
            </box>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
        <visual name="cabin">
          <pose>-0.03 0 {cabin_z} 0 0 0</pose>
          <geometry>
            <box>
              <size>{cabin_lx} {cabin_ly} {cabin_h}</size>
            </box>
          </geometry>
          <material>
            <ambient>{amb}</ambient>
            <diffuse>{diff}</diffuse>
          </material>
        </visual>
        <visual name="windows">
          <pose>-0.03 0 {cabin_z} 0 0 0</pose>
          <geometry>
            <box>
              <size>{win_lx} {win_ly} {win_h}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.15 0.22 0.30 1</ambient>
            <diffuse>0.15 0.22 0.30 1</diffuse>
          </material>
        </visual>
        <visual name="front_lights">
          <pose>{round(lx / 2.0 + 0.005, 3)} 0 {chassis_z} 0 0 0</pose>
          <geometry>
            <box>
              <size>0.02 {round(ly * 0.75, 3)} {round(chassis_h * 0.38, 3)}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.95 0.92 0.70 1</ambient>
            <diffuse>0.95 0.92 0.70 1</diffuse>
          </material>
        </visual>
        <visual name="rear_lights">
          <pose>{round(-lx / 2.0 - 0.005, 3)} 0 {chassis_z} 0 0 0</pose>
          <geometry>
            <box>
              <size>0.02 {round(ly * 0.75, 3)} {round(chassis_h * 0.38, 3)}</size>
            </box>
          </geometry>
          <material>
            <ambient>0.85 0.20 0.15 1</ambient>
            <diffuse>0.85 0.20 0.15 1</diffuse>
          </material>
        </visual>
        <visual name="wheel_fl">
          <pose>{wx} {wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{wheel_r}</radius>
              <length>{wheel_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.14 1</ambient>
            <diffuse>0.12 0.12 0.14 1</diffuse>
          </material>
        </visual>
        <visual name="hub_fl">
          <pose>{wx} {wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{hub_r}</radius>
              <length>{hub_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.85 0.85 0.88 1</ambient>
            <diffuse>0.85 0.85 0.88 1</diffuse>
          </material>
        </visual>
        <visual name="wheel_fr">
          <pose>{wx} {-wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{wheel_r}</radius>
              <length>{wheel_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.14 1</ambient>
            <diffuse>0.12 0.12 0.14 1</diffuse>
          </material>
        </visual>
        <visual name="hub_fr">
          <pose>{wx} {-wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{hub_r}</radius>
              <length>{hub_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.85 0.85 0.88 1</ambient>
            <diffuse>0.85 0.85 0.88 1</diffuse>
          </material>
        </visual>
        <visual name="wheel_rl">
          <pose>{-wx} {wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{wheel_r}</radius>
              <length>{wheel_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.14 1</ambient>
            <diffuse>0.12 0.12 0.14 1</diffuse>
          </material>
        </visual>
        <visual name="hub_rl">
          <pose>{-wx} {wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{hub_r}</radius>
              <length>{hub_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.85 0.85 0.88 1</ambient>
            <diffuse>0.85 0.85 0.88 1</diffuse>
          </material>
        </visual>
        <visual name="wheel_rr">
          <pose>{-wx} {-wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{wheel_r}</radius>
              <length>{wheel_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.12 0.12 0.14 1</ambient>
            <diffuse>0.12 0.12 0.14 1</diffuse>
          </material>
        </visual>
        <visual name="hub_rr">
          <pose>{-wx} {-wy} {wz} 1.570796 0 0</pose>
          <geometry>
            <cylinder>
              <radius>{hub_r}</radius>
              <length>{hub_len}</length>
            </cylinder>
          </geometry>
          <material>
            <ambient>0.85 0.85 0.88 1</ambient>
            <diffuse>0.85 0.85 0.88 1</diffuse>
          </material>
        </visual>
      </link>
    </model>"""


def generate_world_sdf(
    seed: int = 0,
    render_engine: str = 'ogre2',
    rtf: float = 1.0,
    special: int = 0,
) -> str:
    rng = random.Random(int(seed))

    placed_obstacles = []  # list of (x, y, radius_clearance, xml_str)

    def is_valid_pos(x: float, y: float, clearance: float) -> bool:
        if math.hypot(x, y) < (0.95 + clearance):
            return False
        if abs(x) > (3.92 - 0.70 - clearance) or abs(y) > (3.92 - 0.70 - clearance):
            return False
        for ox, oy, oclear, _ in placed_obstacles:
            if math.hypot(x - ox, y - oy) < (clearance + oclear + 0.85):
                return False
        return True

    # 1. Four quadrant pillars (cylinders) with seed-dependent offset
    quadrants = [(-1.65, -1.65), (-1.65, 1.65), (1.65, -1.65), (1.65, 1.65)]
    for idx, (qx, qy) in enumerate(quadrants):
        radius = round(rng.uniform(0.20, 0.28), 3)
        height = 0.60
        for _ in range(50):
            x = round(qx + rng.uniform(-0.45, 0.45), 3)
            y = round(qy + rng.uniform(-0.45, 0.45), 3)
            if is_valid_pos(x, y, radius):
                xml = f"""
    <model name="pillar_{idx + 1}">
      <static>true</static>
      <pose>{x} {y} {height / 2.0:.3f} 0 0 0</pose>
      <link name="link">
        <collision name="collision">
          <geometry>
            <cylinder>
              <radius>{radius}</radius>
              <length>{height}</length>
            </cylinder>
          </geometry>
        </collision>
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
                placed_obstacles.append((x, y, radius, xml))
                break

    # 2. Additional random boxes and cylinders
    colors = [
        ("0.25 0.65 0.35 1", "0.25 0.65 0.35 1"),
        ("0.75 0.30 0.30 1", "0.75 0.30 0.30 1"),
        ("0.30 0.50 0.75 1", "0.30 0.50 0.75 1"),
        ("0.65 0.35 0.65 1", "0.65 0.35 0.65 1"),
    ]
    num_extra = 6
    extra_positions = []  # track (placed_idx, x, y, yaw, i)
    for i in range(num_extra):
        shape = rng.choice(['box', 'cylinder'])
        amb, diff = colors[i % len(colors)]
        height = 0.50
        for _ in range(100):
            x = round(rng.uniform(-3.0, 3.0), 3)
            y = round(rng.uniform(-3.0, 3.0), 3)
            yaw = round(rng.uniform(-math.pi, math.pi), 3)
            if shape == 'box':
                sx = round(rng.uniform(0.30, 0.55), 3)
                sy = round(rng.uniform(0.25, 0.45), 3)
                clearance = 0.5 * math.hypot(sx, sy)
                if is_valid_pos(x, y, clearance):
                    xml = make_box_xml(f"obstacle_box_{i + 1}", x, y, yaw, sx, sy, height, amb, diff)
                    extra_positions.append((len(placed_obstacles), x, y, yaw, i))
                    placed_obstacles.append((x, y, clearance, xml))
                    break
            else:
                radius = round(rng.uniform(0.18, 0.26), 3)
                if is_valid_pos(x, y, radius):
                    xml = make_cylinder_xml(f"obstacle_cyl_{i + 1}", x, y, radius, height, amb, diff)
                    extra_positions.append((len(placed_obstacles), x, y, yaw, i))
                    placed_obstacles.append((x, y, radius, xml))
                    break

    # 3. Optional replacement of N obstacles with person / vehicle (deterministic by seed)
    if int(special) > 0:
        special_rng = random.Random(int(seed) * 1009 + 777)
        n_replace = min(int(special), len(extra_positions))
        chosen_slots = extra_positions[:n_replace]
        for slot_idx, (p_idx, x, y, yaw, obs_i) in enumerate(chosen_slots):
            # Alternate person and vehicle so N>=2 always includes both classes
            kind = 'person' if (slot_idx % 2 == 0) else 'vehicle'
            c_idx = (obs_i + slot_idx) % len(TRAIN_COLORS)
            amb, diff = TRAIN_COLORS[c_idx]
            s1 = round(special_rng.uniform(0.85, 1.15), 3)
            s2 = round(special_rng.uniform(0.85, 1.15), 3)
            s3 = round(special_rng.uniform(0.85, 1.15), 3)
            if kind == 'person':
                pants = PANTS_COLORS[slot_idx % len(PANTS_COLORS)]
                xml = make_person_xml(
                    f"obstacle_person_{obs_i + 1}",
                    x,
                    y,
                    yaw,
                    scale_r=s1,
                    scale_z=s2,
                    amb=amb,
                    diff=diff,
                    pants_color=pants,
                )
                placed_obstacles[p_idx] = (x, y, 0.25 * s1, xml)
            else:
                xml = make_vehicle_xml(
                    f"obstacle_vehicle_{obs_i + 1}",
                    x,
                    y,
                    yaw,
                    scale_x=s1,
                    scale_y=s2,
                    scale_z=s3,
                    amb=amb,
                    diff=diff,
                )
                placed_obstacles[p_idx] = (x, y, 0.50 * max(s1, s2), xml)

    obstacles_xml = "\n".join(item[3] for item in placed_obstacles)

    sdf_content = f"""<?xml version="1.0" ?>
<!-- Auto-generated room world (8x8m) with seed={seed}, render_engine={render_engine} -->
<sdf version="1.10">
  <world name="room_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>{rtf}</real_time_factor>
    </physics>

    <!-- Required Gazebo Sim 10.5 system plugins -->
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
    <plugin
      filename="gz-sim-imu-system"
      name="gz::sim::systems::Imu">
    </plugin>

    <!-- Disable shadows for lightweight rendering -->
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

    <!-- Ground Plane -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>10 10</size>
            </plane>
          </geometry>
        </collision>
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

    <!-- Outer 8x8m Room Walls -->
    <model name="room_walls">
      <static>true</static>
      <link name="wall_north">
        <pose>0 4.0 0.4 0 0 0</pose>
        <collision name="collision">
          <geometry><box><size>8.15 0.15 0.8</size></box></geometry>
        </collision>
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
        <collision name="collision">
          <geometry><box><size>8.15 0.15 0.8</size></box></geometry>
        </collision>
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
        <collision name="collision">
          <geometry><box><size>0.15 8.15 0.8</size></box></geometry>
        </collision>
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
        <collision name="collision">
          <geometry><box><size>0.15 8.15 0.8</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>0.15 8.15 0.8</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
{obstacles_xml}
  </world>
</sdf>
"""
    return sdf_content


def main():
    parser = argparse.ArgumentParser(description='Generate room.sdf from seed')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for obstacle layout')
    parser.add_argument('--render-engine', type=str, default='ogre2', help='Gazebo sensors render engine')
    parser.add_argument('--rtf', type=float, default=1.0, help='Target real_time_factor')
    parser.add_argument(
        '--special',
        type=int,
        default=0,
        help='Number of extra obstacles to replace with person/vehicle (default: 0)',
    )
    parser.add_argument('--output', type=str, required=True, help='Output SDF file path')
    # ---- Step 5 options (all default OFF: default output is byte-identical to Steps 1-4) ----
    parser.add_argument('--layout', type=str, default='room', choices=['room', 'maze'],
                        help='World layout: room (default, unchanged) or maze')
    parser.add_argument('--cell-size', type=float, default=1.4, help='[maze] cell pitch in metres')
    parser.add_argument('--rows', type=int, default=6, help='[maze] number of rows')
    parser.add_argument('--cols', type=int, default=6, help='[maze] number of columns')
    parser.add_argument('--loops', type=int, default=4, help='[maze] walls removed to create loops')
    parser.add_argument('--start', type=str, default='', help='start pose "x,y,yaw" (world frame)')
    parser.add_argument('--start-cell', type=str, default='', help='[maze] start cell "r,c"')
    parser.add_argument('--goal', type=str, default='', help='goal "x,y" (world frame)')
    parser.add_argument('--goal-cell', type=str, default='', help='[maze] goal cell "r,c"')
    parser.add_argument('--obstacles', type=int, default=0, help='[maze] obstacles placed inside corridors')
    parser.add_argument('--obstacle-seed', type=int, default=0, help='[maze] seed for obstacle placement')
    parser.add_argument('--obstacle-types', type=str, default='box,cylinder,person,vehicle')
    parser.add_argument('--block-corridor', action='store_true', help='[maze] reserved for Step 6 (unused now)')
    parser.add_argument('--info-out', type=str, default='', help='write scenario info JSON here')
    parser.add_argument('--preview-out', type=str, default='', help='write top-down preview PNG here')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    step5_used = any([
        args.layout != 'room', args.start, args.start_cell, args.goal, args.goal_cell, args.obstacles,
        args.info_out, args.preview_out,
    ])
    if not step5_used:
        content = generate_world_sdf(
            seed=args.seed,
            render_engine=args.render_engine,
            rtf=args.rtf,
            special=args.special,
        )
    else:
        try:
            from xe_tu_hanh.maze_world import info_to_json, render_preview, resolve_scenario
        except ImportError:
            from maze_world import info_to_json, render_preview, resolve_scenario  # type: ignore
        try:
            sc = resolve_scenario(
                layout=args.layout, seed=args.seed, special=args.special, render_engine=args.render_engine,
                rtf=args.rtf, cell_size=args.cell_size, rows=args.rows, cols=args.cols, loops=args.loops,
                start=args.start, start_cell=args.start_cell, goal=args.goal, goal_cell=args.goal_cell,
                obstacles=args.obstacles, obstacle_seed=args.obstacle_seed,
                obstacle_types=args.obstacle_types, block_corridor=args.block_corridor,
            )
        except ValueError as exc:
            raise SystemExit(f'[gen_world] INVALID SCENARIO: {exc}')
        content = sc['sdf']
        info = sc['info']
        print(f"[gen_world] layout={info['layout']} start={sc['start']} goal={sc['goal']} "
              f"sha256={info['sdf_sha256']}")
        if 'shortest_path_m' in info:
            print(f"[gen_world] shortest path = {info['shortest_path_m']} m (any-angle, inflated), "
                  f"grid8 = {info['shortest_path_grid8_m']} m")
        if args.info_out:
            with open(args.info_out, 'w', encoding='utf-8') as f:
                f.write(info_to_json(info))
        if args.preview_out:
            render_preview(sc, args.preview_out)
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(content)


if __name__ == '__main__':
    main()
