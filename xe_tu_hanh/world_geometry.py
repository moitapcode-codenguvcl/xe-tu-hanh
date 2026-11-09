#!/usr/bin/env python3
"""Geometry helpers derived directly from a generated SDF world (single source of truth).

Everything here works in the WORLD frame (same frame as gen_world.py / Gazebo):
  - parse collision primitives (boxes / cylinders) out of the SDF text,
  - point clearance, occupancy-grid rasterisation, inflation, shortest path,
  - ground-truth grids/surface points for SLAM scoring,
  - world <-> slam `map` frame transform (map frame origin = robot start pose).
"""

import heapq
import math
import xml.etree.ElementTree as ET
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------------------
# Angle & Quaternion helpers (shared across nodes and scripts)
# ----------------------------------------------------------------------------------------
def normalize_angle(a: float) -> float:
    """Wrap angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    """Convert planar yaw (radians) into quaternion (qx, qy, qz, qw)."""
    half = 0.5 * yaw
    return (0.0, 0.0, math.sin(half), math.cos(half))


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw (radians) from quaternion (qx, qy, qz, qw)."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


# ----------------------------------------------------------------------------------------
# SDF -> primitives
# ----------------------------------------------------------------------------------------
def _pose6(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    if not text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v = [float(t) for t in text.strip().split()]
    v += [0.0] * (6 - len(v))
    return tuple(v[:6])  # type: ignore[return-value]


def _compose2d(parent: Tuple[float, float, float], child: Tuple[float, float, float]) -> Tuple[float, float, float]:
    px, py, pyaw = parent
    cx, cy, cyaw = child
    c, s = math.cos(pyaw), math.sin(pyaw)
    return (px + c * cx - s * cy, py + s * cx + c * cy, pyaw + cyaw)


def parse_sdf_primitives(sdf_xml: str) -> List[Dict]:
    """Return collision primitives in world frame: {'kind','name','x','y','yaw', 'sx','sy' | 'r'}."""
    root = ET.fromstring(sdf_xml)
    world = root.find('world')
    prims: List[Dict] = []
    for model in world.findall('model'):
        name = model.attrib.get('name', '')
        if name == 'ground_plane':
            continue
        mp = _pose6(model.findtext('pose'))
        for link in model.findall('link'):
            lp = _pose6(link.findtext('pose'))
            for col in link.findall('collision'):
                cp = _pose6(col.findtext('pose'))
                geom = col.find('geometry')
                if geom is None:
                    continue
                x, y, yaw = _compose2d(
                    _compose2d((mp[0], mp[1], mp[5]), (lp[0], lp[1], lp[5])), (cp[0], cp[1], cp[5])
                )
                box = geom.find('box')
                cyl = geom.find('cylinder')
                if box is not None:
                    sx, sy, _ = [float(t) for t in box.findtext('size').split()]
                    prims.append({'kind': 'box', 'name': name, 'x': x, 'y': y, 'yaw': yaw, 'sx': sx, 'sy': sy})
                elif cyl is not None:
                    prims.append({'kind': 'cyl', 'name': name, 'x': x, 'y': y, 'yaw': 0.0,
                                  'r': float(cyl.findtext('radius'))})
    return prims


def signed_distance(px, py, prim: Dict):
    """Signed distance from point(s) to a primitive surface (negative inside). Vectorised."""
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    if prim['kind'] == 'cyl':
        return np.hypot(px - prim['x'], py - prim['y']) - prim['r']
    c, s = math.cos(-prim['yaw']), math.sin(-prim['yaw'])
    dx, dy = px - prim['x'], py - prim['y']
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    qx = np.abs(lx) - prim['sx'] / 2.0
    qy = np.abs(ly) - prim['sy'] / 2.0
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside


def clearance(px: float, py: float, prims: Sequence[Dict], ignore: Sequence[str] = ()) -> float:
    """Distance from a point to the nearest solid surface (<0 if inside)."""
    best = float('inf')
    for p in prims:
        if p['name'] in ignore:
            continue
        best = min(best, float(signed_distance(px, py, p)))
    return best


def world_bounds(prims: Sequence[Dict], margin: float = 0.3) -> Tuple[float, float, float, float]:
    xs, ys = [], []
    for p in prims:
        if p['kind'] == 'cyl':
            xs += [p['x'] - p['r'], p['x'] + p['r']]
            ys += [p['y'] - p['r'], p['y'] + p['r']]
        else:
            hx, hy = p['sx'] / 2.0, p['sy'] / 2.0
            c, s = abs(math.cos(p['yaw'])), abs(math.sin(p['yaw']))
            ex, ey = hx * c + hy * s, hx * s + hy * c
            xs += [p['x'] - ex, p['x'] + ex]
            ys += [p['y'] - ey, p['y'] + ey]
    return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)


# ----------------------------------------------------------------------------------------
# Occupancy grid in world frame
# ----------------------------------------------------------------------------------------
class WorldGrid:
    """Boolean occupancy grid (True = solid) in world frame, resolution `res`."""

    def __init__(self, prims: Sequence[Dict], res: float = 0.05, margin: float = 0.3,
                 bounds: Optional[Tuple[float, float, float, float]] = None) -> None:
        self.prims = list(prims)
        self.res = float(res)
        xmin, ymin, xmax, ymax = bounds if bounds else world_bounds(prims, margin)
        self.ox = math.floor(xmin / res) * res
        self.oy = math.floor(ymin / res) * res
        self.w = int(math.ceil((xmax - self.ox) / res))
        self.h = int(math.ceil((ymax - self.oy) / res))
        xs = self.ox + (np.arange(self.w) + 0.5) * res
        ys = self.oy + (np.arange(self.h) + 0.5) * res
        self.X, self.Y = np.meshgrid(xs, ys)  # shape (h, w)
        occ = np.zeros((self.h, self.w), dtype=bool)
        for p in self.prims:
            occ |= signed_distance(self.X, self.Y, p) <= 0.0
        self.occ = occ

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def center(self, iy: int, ix: int) -> Tuple[float, float]:
        return self.ox + (ix + 0.5) * self.res, self.oy + (iy + 0.5) * self.res

    def inflated(self, radius: float) -> np.ndarray:
        """Occupancy dilated by a disk of `radius` metres (exact via signed distance to prims)."""
        if radius <= 0.0:
            return self.occ.copy()
        inf = np.zeros_like(self.occ)
        for p in self.prims:
            inf |= signed_distance(self.X, self.Y, p) <= radius
        return inf

    # ---- connectivity / paths --------------------------------------------------------
    def reachable(self, blocked: np.ndarray, start_xy: Tuple[float, float]) -> np.ndarray:
        iy, ix = self.cell(*start_xy)
        seen = np.zeros_like(blocked)
        if not (0 <= iy < self.h and 0 <= ix < self.w) or blocked[iy, ix]:
            return seen
        dq = deque([(iy, ix)])
        seen[iy, ix] = True
        while dq:
            y, x = dq.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < self.h and 0 <= nx < self.w and not blocked[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    dq.append((ny, nx))
        return seen

    def shortest_path(self, blocked: np.ndarray, start_xy: Tuple[float, float],
                      goal_xy: Tuple[float, float]) -> Optional[Dict]:
        """8-connected Dijkstra + greedy line-of-sight smoothing. Returns None if unreachable."""
        s = self.cell(*start_xy)
        g = self.cell(*goal_xy)
        for (iy, ix) in (s, g):
            if not (0 <= iy < self.h and 0 <= ix < self.w) or blocked[iy, ix]:
                return None
        dist = np.full((self.h, self.w), np.inf)
        prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
        dist[s] = 0.0
        heap = [(0.0, s)]
        nbrs = [(-1, -1, 1.41421356), (-1, 0, 1.0), (-1, 1, 1.41421356), (0, -1, 1.0),
                (0, 1, 1.0), (1, -1, 1.41421356), (1, 0, 1.0), (1, 1, 1.41421356)]
        while heap:
            d, (y, x) = heapq.heappop(heap)
            if d > dist[y, x]:
                continue
            if (y, x) == g:
                break
            for dy, dx, cst in nbrs:
                ny, nx = y + dy, x + dx
                if 0 <= ny < self.h and 0 <= nx < self.w and not blocked[ny, nx]:
                    if dy and dx and (blocked[y, nx] or blocked[ny, x]):
                        continue
                    nd = d + cst
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        prev[(ny, nx)] = (y, x)
                        heapq.heappush(heap, (nd, (ny, nx)))
        if not np.isfinite(dist[g]):
            return None
        path = [g]
        while path[-1] != s:
            path.append(prev[path[-1]])
        path.reverse()
        pts = [self.center(*c) for c in path]
        pts[0] = start_xy
        pts[-1] = goal_xy
        raw_len = float(dist[g]) * self.res
        # greedy any-angle smoothing (line of sight on the inflated grid)
        smooth = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._line_free(blocked, pts[i], pts[j]):
                j -= 1
            smooth.append(pts[j])
            i = j
        smooth_len = sum(math.hypot(smooth[k + 1][0] - smooth[k][0], smooth[k + 1][1] - smooth[k][1])
                         for k in range(len(smooth) - 1))
        return {'raw_len_m': raw_len, 'smooth_len_m': smooth_len, 'grid_path': pts, 'smooth_path': smooth}

    def _line_free(self, blocked: np.ndarray, a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res * 0.5)))
        for k in range(n + 1):
            t = k / n
            iy, ix = self.cell(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            if not (0 <= iy < self.h and 0 <= ix < self.w) or blocked[iy, ix]:
                return False
        return True


# ----------------------------------------------------------------------------------------
# Ground truth for SLAM scoring
# ----------------------------------------------------------------------------------------
def _perimeter_points(p: Dict, step: float = 0.01) -> np.ndarray:
    if p['kind'] == 'cyl':
        n = max(24, int(2 * math.pi * p['r'] / step))
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.column_stack((p['x'] + p['r'] * np.cos(a), p['y'] + p['r'] * np.sin(a)))
    hx, hy = p['sx'] / 2.0, p['sy'] / 2.0
    nu = max(2, int(p['sx'] / step))
    nv = max(2, int(p['sy'] / step))
    us = np.linspace(-hx, hx, nu)
    vs = np.linspace(-hy, hy, nv)
    pts = [np.column_stack((us, np.full_like(us, -hy))), np.column_stack((us, np.full_like(us, hy))),
           np.column_stack((np.full_like(vs, -hx), vs)), np.column_stack((np.full_like(vs, hx), vs))]
    loc = np.vstack(pts)
    c, s = math.cos(p['yaw']), math.sin(p['yaw'])
    return np.column_stack((p['x'] + loc[:, 0] * c - loc[:, 1] * s, p['y'] + loc[:, 0] * s + loc[:, 1] * c))


def build_ground_truth(prims: Sequence[Dict], interior_xy: Tuple[float, float], res: float = 0.05,
                       surf_step: float = 0.01) -> Dict:
    """Ground truth in WORLD frame: visible-surface points (as seen from inside) + free interior cells."""
    grid = WorldGrid(prims, res=res, margin=0.3)
    interior = grid.reachable(grid.occ, interior_xy)
    # visible surface = perimeter points (not buried inside another primitive) touching interior free space
    chunks = []
    for i, p in enumerate(prims):
        pts = _perimeter_points(p, surf_step)
        keep = np.ones(len(pts), dtype=bool)
        for j, q in enumerate(prims):
            if i != j:
                keep &= signed_distance(pts[:, 0], pts[:, 1], q) > 1e-6
        pts = pts[keep]
        if len(pts) == 0:
            continue
        vis = np.zeros(len(pts), dtype=bool)
        for dx, dy in ((0.07, 0), (-0.07, 0), (0, 0.07), (0, -0.07)):
            iy = np.floor((pts[:, 1] + dy - grid.oy) / res).astype(int)
            ix = np.floor((pts[:, 0] + dx - grid.ox) / res).astype(int)
            ok = (iy >= 0) & (iy < grid.h) & (ix >= 0) & (ix < grid.w)
            vis[ok] |= interior[iy[ok], ix[ok]]
        chunks.append(pts[vis])
    surface_pts = np.vstack(chunks) if chunks else np.zeros((0, 2))
    # cells of the surface (for recall counting), deduplicated at grid resolution
    cells = {(int(math.floor((x - grid.ox) / res)), int(math.floor((y - grid.oy) / res))) for x, y in surface_pts}
    surface_cell_centers = np.array([(grid.ox + (ix + 0.5) * res, grid.oy + (iy + 0.5) * res) for ix, iy in cells])
    gt = np.full((grid.h, grid.w), -1, dtype=np.int8)
    gt[interior] = 0
    for ix, iy in cells:
        gt[iy, ix] = 100
    return {
        'grid': grid, 'res': res, 'origin_x': grid.ox, 'origin_y': grid.oy, 'width': grid.w, 'height': grid.h,
        'gt_grid': gt, 'interior': interior, 'surface_pts': surface_pts,
        'surface_cell_centers': surface_cell_centers,
        'free_cell_centers': np.column_stack((grid.X[interior], grid.Y[interior])),
    }


def save_pgm_yaml(gt: Dict, out_dir: str, name: str) -> Tuple[str, str]:
    import os
    os.makedirs(out_dir, exist_ok=True)
    g = gt['gt_grid']
    img = np.full(g.shape, 205, dtype=np.uint8)
    img[g == 0] = 254
    img[g == 100] = 0
    pgm = os.path.join(out_dir, f'{name}.pgm')
    yml = os.path.join(out_dir, f'{name}.yaml')
    with open(pgm, 'wb') as f:
        f.write(f"P5\n{gt['width']} {gt['height']}\n255\n".encode('ascii'))
        f.write(np.flipud(img).tobytes())
    with open(yml, 'w', encoding='utf-8') as f:
        f.write(f"image: {name}.pgm\nmode: trinary\nresolution: {gt['res']:.3f}\n"
                f"origin: [{gt['origin_x']:.3f}, {gt['origin_y']:.3f}, 0.0]\nnegate: 0\n"
                f"occupied_thresh: 0.65\nfree_thresh: 0.196\n")
    return pgm, yml


# ----------------------------------------------------------------------------------------
# world <-> map frame
# ----------------------------------------------------------------------------------------
def world_to_map(pts, start: Tuple[float, float, float]):
    """map frame = frame whose origin is the robot start pose (x, y, yaw) expressed in world."""
    pts = np.asarray(pts, dtype=np.float64)
    sx, sy, syaw = start
    c, s = math.cos(-syaw), math.sin(-syaw)
    d = pts - np.array([sx, sy])
    return np.column_stack((d[..., 0] * c - d[..., 1] * s, d[..., 0] * s + d[..., 1] * c)) if pts.ndim == 2 else \
        np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])


def map_to_world(pts, start: Tuple[float, float, float]):
    pts = np.asarray(pts, dtype=np.float64)
    sx, sy, syaw = start
    c, s = math.cos(syaw), math.sin(syaw)
    if pts.ndim == 2:
        return np.column_stack((sx + pts[:, 0] * c - pts[:, 1] * s, sy + pts[:, 0] * s + pts[:, 1] * c))
    return np.array([sx + pts[0] * c - pts[1] * s, sy + pts[0] * s + pts[1] * c])


# ----------------------------------------------------------------------------------------
# Maze cell-graph route planning (shared by goal_manager, avoid_obstacle and tests)
# ----------------------------------------------------------------------------------------
def nearest_cell(cells_xy: Dict[str, Tuple[float, float]], x: float, y: float) -> Optional[str]:
    """Key ('r,c') of the maze cell whose centre is closest to the world point (x, y)."""
    if not cells_xy:
        return None
    return min(cells_xy, key=lambda k: math.hypot(x - cells_xy[k][0], y - cells_xy[k][1]))


def plan_cell_path(adj: Dict[str, List[str]], start_k: str, goal_k: str) -> Optional[List[str]]:
    """Shortest route (fewest cells, BFS) from start_k to goal_k, both included. None if unreachable."""
    if start_k == goal_k:
        return [start_k]
    prev = {start_k: None}
    q = deque([start_k])
    while q:
        cur = q.popleft()
        for nb in adj.get(cur, []):
            if nb in prev:
                continue
            prev[nb] = cur
            if nb == goal_k:
                path = [nb]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(nb)
    return None


def path_length(cells_xy: Dict[str, Tuple[float, float]], path: Sequence[str]) -> float:
    """Total centre-to-centre length (m) of a cell route."""
    return sum(
        math.hypot(cells_xy[a][0] - cells_xy[b][0], cells_xy[a][1] - cells_xy[b][1])
        for a, b in zip(path[:-1], path[1:])
    )


def polyline_length(pts: Sequence[Tuple[float, float]]) -> float:
    """Total Euclidean length (m) of a 2D polyline [(x0, y0), (x1, y1), ...]."""
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1])
        for a, b in zip(pts[:-1], pts[1:])
    )


def _snap_to_free(grid: 'WorldGrid', blocked: np.ndarray, xy: Tuple[float, float]) -> Tuple[float, float]:
    """If (x, y) lies on a blocked cell, snap it to the nearest unblocked cell centre."""
    iy, ix = grid.cell(*xy)
    if 0 <= iy < grid.h and 0 <= ix < grid.w and not blocked[iy, ix]:
        return xy
    free_ys, free_xs = np.where(~blocked)
    if len(free_ys) == 0:
        return xy
    d2 = (grid.X[free_ys, free_xs] - xy[0]) ** 2 + (grid.Y[free_ys, free_xs] - xy[1]) ** 2
    idx = int(np.argmin(d2))
    return float(grid.X[free_ys[idx], free_xs[idx]]), float(grid.Y[free_ys[idx], free_xs[idx]])


def plan_world_path(
    sdf_xml: str,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    inflate_radius: float = 0.24,
) -> Optional[List[Tuple[float, float]]]:
    """Plan a smooth collision-free shortest path in WORLD frame directly from an SDF string."""
    prims = parse_sdf_primitives(sdf_xml)
    if not prims:
        return [start_xy, goal_xy]
    grid = WorldGrid(prims, res=0.06, margin=0.3)
    for rad in (inflate_radius, 0.16, 0.08):
        blocked = grid.inflated(rad)
        s_xy = _snap_to_free(grid, blocked, start_xy)
        g_xy = _snap_to_free(grid, blocked, goal_xy)
        res = grid.shortest_path(blocked, s_xy, g_xy)
        if res is not None and res.get('smooth_path'):
            return [(float(p[0]), float(p[1])) for p in res['smooth_path']]
    return None

