#!/usr/bin/env python3
"""Compact geometry and cell-graph helpers shared across city demo nodes and tests."""

from collections import deque
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

_TWO_PI = 2.0 * math.pi


def load_city_info() -> Dict:
    """Load `maps/current_scenario_info.json` from the installed `xe_tu_hanh` share directory."""
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory('xe_tu_hanh'), 'maps', 'current_scenario_info.json')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def normalize_angle(a: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return (a + math.pi) % _TWO_PI - math.pi


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    """Convert planar yaw (radians) into quaternion (qx, qy, qz, qw)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw (radians) from quaternion (qx, qy, qz, qw)."""
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _pose2d(text: Optional[str]) -> Tuple[float, float, float]:
    if not text:
        return (0.0, 0.0, 0.0)
    parts = text.split()
    n = len(parts)
    return (float(parts[0]) if n > 0 else 0.0,
            float(parts[1]) if n > 1 else 0.0,
            float(parts[5]) if n > 5 else 0.0)


def _compose2d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    if b == (0.0, 0.0, 0.0):
        return a
    if a == (0.0, 0.0, 0.0):
        return b
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def parse_sdf_primitives(sdf_xml: str) -> List[Dict]:
    """Return collision primitives in world frame: {'kind','name','link','x','y','yaw','sx','sy'|'r'}."""
    world = ET.fromstring(sdf_xml).find('world')
    if world is None:
        return []
    prims: List[Dict] = []
    for model in world.findall('model'):
        name = model.attrib.get('name', '')
        if name == 'ground_plane':
            continue
        mp = _pose2d(model.findtext('pose'))
        for link in model.findall('link'):
            lname = link.attrib.get('name', '')
            ml = _compose2d(mp, _pose2d(link.findtext('pose')))
            for col in link.findall('collision'):
                geom = col.find('geometry')
                if geom is None:
                    continue
                x, y, yaw = _compose2d(ml, _pose2d(col.findtext('pose')))
                box = geom.find('box')
                if box is not None:
                    sx, sy, _ = (float(t) for t in box.findtext('size').split())
                    prims.append({'kind': 'box', 'name': name, 'link': lname,
                                  'x': x, 'y': y, 'yaw': yaw, 'sx': sx, 'sy': sy})
                else:
                    cyl = geom.find('cylinder')
                    if cyl is not None:
                        prims.append({'kind': 'cyl', 'name': name, 'link': lname,
                                      'x': x, 'y': y, 'yaw': 0.0, 'r': float(cyl.findtext('radius'))})
    return prims


def nearest_cell(cells_xy: Dict[str, Tuple[float, float]], x: float, y: float) -> Optional[str]:
    """Key ('r,c') of the cell whose centre is closest to world point (x, y)."""
    if not cells_xy:
        return None
    best_k = None
    best_d2 = float('inf')
    for k, (cx, cy) in cells_xy.items():
        dx = x - cx
        dy = y - cy
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_k = k
    return best_k


def plan_cell_path(adj: Dict[str, List[str]], start_k: str, goal_k: str) -> Optional[List[str]]:
    """Shortest cell route (BFS) from start_k to goal_k, both included. None if unreachable."""
    if start_k == goal_k:
        return [start_k]
    prev: Dict[str, Optional[str]] = {start_k: None}
    q = deque([start_k])
    while q:
        cur = q.popleft()
        for nb in adj.get(cur, ()):
            if nb in prev:
                continue
            prev[nb] = cur
            if nb == goal_k:
                path = [nb]
                p = cur
                while p is not None:
                    path.append(p)
                    p = prev[p]
                path.reverse()
                return path
            q.append(nb)
    return None


def path_length(cells_xy: Dict[str, Tuple[float, float]], path: Sequence[str]) -> float:
    """Total centre-to-centre length (m) of a cell route."""
    total = 0.0
    for i in range(len(path) - 1):
        ax, ay = cells_xy[path[i]]
        bx, by = cells_xy[path[i + 1]]
        total += math.hypot(ax - bx, ay - by)
    return total


def polyline_length(pts: Sequence[Tuple[float, float]]) -> float:
    """Total Euclidean length (m) of a 2D polyline."""
    total = 0.0
    for i in range(len(pts) - 1):
        total += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
    return total
