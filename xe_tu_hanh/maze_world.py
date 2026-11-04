#!/usr/bin/env python3
"""Deterministic maze world (`layout:=maze`) + start/goal resolution + obstacles on the route.

World frame conventions (same frame as Gazebo / gen_world.py):
  * Maze is centred on the origin. Cell (r, c): r = row index growing towards +y (north),
    c = column index growing towards +x (east). Cell centre:
        x = x0 + (c + 0.5) * cell_size,   y = y0 + (r + 0.5) * cell_size,
        x0 = -cols * cell_size / 2,       y0 = -rows * cell_size / 2.
  * So cell (0, 0) is the SOUTH-WEST corner cell; (rows-1, cols-1) is the NORTH-EAST corner cell.
  * Walls sit on the grid lines, thickness `wall_thickness`; the clear corridor width is
    `cell_size - wall_thickness` and must be >= `min_corridor_width` (default 1.2 m).
"""

import hashlib
import json
import math
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

try:  # package import (ros2 launch / entry points)
    from xe_tu_hanh import gen_world as _gw
    from xe_tu_hanh import world_geometry as wg
except ImportError:  # flat import (scripts/ directory on sys.path)
    import gen_world as _gw  # type: ignore
    import world_geometry as wg  # type: ignore

Cell = Tuple[int, int]
Edge = Tuple[Cell, Cell]

# (name, dr, dc, yaw) in order E, N, W, S
DIRS: List[Tuple[str, int, int, float]] = [
    ('E', 0, 1, 0.0),
    ('N', 1, 0, math.pi / 2.0),
    ('W', 0, -1, math.pi),
    ('S', -1, 0, -math.pi / 2.0),
]


def _edge(a: Cell, b: Cell) -> Edge:
    return (a, b) if a <= b else (b, a)


# ----------------------------------------------------------------------------------------
# Maze topology
# ----------------------------------------------------------------------------------------
class Maze:
    def __init__(self, rows: int, cols: int, cell_size: float, wall_thickness: float,
                 wall_height: float, open_edges: set) -> None:
        self.rows, self.cols = rows, cols
        self.cell_size = cell_size
        self.t = wall_thickness
        self.wall_height = wall_height
        self.open_edges = open_edges
        self.x0 = -cols * cell_size / 2.0
        self.y0 = -rows * cell_size / 2.0

    def center(self, cell: Cell) -> Tuple[float, float]:
        r, c = cell
        return (self.x0 + (c + 0.5) * self.cell_size, self.y0 + (r + 0.5) * self.cell_size)

    def cell_of(self, x: float, y: float) -> Optional[Cell]:
        c = int(math.floor((x - self.x0) / self.cell_size))
        r = int(math.floor((y - self.y0) / self.cell_size))
        return (r, c) if 0 <= r < self.rows and 0 <= c < self.cols else None

    @property
    def clearance(self) -> float:
        return self.cell_size - self.t

    def cells(self) -> List[Cell]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]

    def neighbours(self, cell: Cell) -> List[Tuple[str, Cell, float]]:
        out = []
        for name, dr, dc, yaw in DIRS:
            nb = (cell[0] + dr, cell[1] + dc)
            if 0 <= nb[0] < self.rows and 0 <= nb[1] < self.cols and _edge(cell, nb) in self.open_edges:
                out.append((name, nb, yaw))
        return out

    def degree(self, cell: Cell) -> int:
        return len(self.neighbours(cell))

    def dead_ends(self) -> List[Cell]:
        return [c for c in self.cells() if self.degree(c) == 1]

    def junctions(self) -> List[Cell]:
        return [c for c in self.cells() if self.degree(c) >= 3]

    def bfs_path(self, a: Cell, b: Cell) -> Optional[List[Cell]]:
        prev = {a: None}
        dq = deque([a])
        while dq:
            cur = dq.popleft()
            if cur == b:
                break
            for _, nb, _ in self.neighbours(cur):
                if nb not in prev:
                    prev[nb] = cur
                    dq.append(nb)
        if b not in prev:
            return None
        path = [b]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        return path[::-1]

    def connected_count(self) -> int:
        seen = {(0, 0)}
        dq = deque([(0, 0)])
        while dq:
            cur = dq.popleft()
            for _, nb, _ in self.neighbours(cur):
                if nb not in seen:
                    seen.add(nb)
                    dq.append(nb)
        return len(seen)

    def cyclomatic(self) -> int:
        return len(self.open_edges) - self.rows * self.cols + 1

    def longest_featureless_cells(self) -> int:
        """Longest straight run of cells that each have exactly two OPPOSITE openings (no side exits)."""
        best = 0
        for horizontal in (True, False):
            lines = range(self.rows) if horizontal else range(self.cols)
            span = self.cols if horizontal else self.rows
            for ln in lines:
                run = 0
                for k in range(span):
                    cell = (ln, k) if horizontal else (k, ln)
                    names = sorted(n for n, _, _ in self.neighbours(cell))
                    straight = names == (['E', 'W'] if horizontal else ['N', 'S'])
                    run = run + 1 if straight else 0
                    best = max(best, run)
        return best

    def wall_boxes(self) -> List[Tuple[str, float, float, float, float]]:
        """Merged wall boxes: (name, cx, cy, size_x, size_y)."""
        cs, t = self.cell_size, self.t
        boxes = []
        for r in range(self.rows + 1):  # horizontal lines y = y0 + r*cs
            c = 0
            while c < self.cols:
                closed = r in (0, self.rows) or _edge((r - 1, c), (r, c)) not in self.open_edges
                if not closed:
                    c += 1
                    continue
                c1 = c
                while c1 + 1 < self.cols and (r in (0, self.rows) or
                                              _edge((r - 1, c1 + 1), (r, c1 + 1)) not in self.open_edges):
                    c1 += 1
                n = c1 - c + 1
                boxes.append((f'wall_h_{r}_{c}_{c1}', self.x0 + (c + c1 + 1) / 2.0 * cs, self.y0 + r * cs,
                              n * cs + t, t))
                c = c1 + 1
        for c in range(self.cols + 1):  # vertical lines x = x0 + c*cs
            r = 0
            while r < self.rows:
                closed = c in (0, self.cols) or _edge((r, c - 1), (r, c)) not in self.open_edges
                if not closed:
                    r += 1
                    continue
                r1 = r
                while r1 + 1 < self.rows and (c in (0, self.cols) or
                                              _edge((r1 + 1, c - 1), (r1 + 1, c)) not in self.open_edges):
                    r1 += 1
                n = r1 - r + 1
                boxes.append((f'wall_v_{c}_{r}_{r1}', self.x0 + c * cs, self.y0 + (r + r1 + 1) / 2.0 * cs,
                              t, n * cs + t))
                r = r1 + 1
        return boxes


def generate_maze(seed: int, rows: int = 6, cols: int = 6, loops: int = 4, cell_size: float = 1.4,
                  wall_thickness: float = 0.15, wall_height: float = 0.8,
                  min_corridor_width: float = 1.2, max_straight_cells: int = 2, min_dead_ends: int = 2,
                  max_attempts: int = 400) -> Tuple[Maze, Dict]:
    """Seeded perfect maze (recursive backtracker) + `loops` removed walls (cycles)."""
    if cell_size - wall_thickness < min_corridor_width - 1e-9:
        raise ValueError(
            f'Corridor clear width {cell_size - wall_thickness:.3f} m (= cell_size {cell_size} - wall_thickness '
            f'{wall_thickness}) is below the required minimum {min_corridor_width} m. Increase cell_size.')
    if rows < 2 or cols < 2:
        raise ValueError('maze needs rows >= 2 and cols >= 2')
    best, best_score, best_attempt = None, None, -1
    for attempt in range(max_attempts):
        rng = random.Random(f'maze:{seed}:{attempt}')
        open_edges: set = set()
        visited = {(0, 0)}
        stack = [(0, 0)]
        while stack:
            cur = stack[-1]
            nbs = []
            for _, dr, dc, _ in DIRS:
                nb = (cur[0] + dr, cur[1] + dc)
                if 0 <= nb[0] < rows and 0 <= nb[1] < cols and nb not in visited:
                    nbs.append(nb)
            if not nbs:
                stack.pop()
                continue
            nb = rng.choice(nbs)
            open_edges.add(_edge(cur, nb))
            visited.add(nb)
            stack.append(nb)
        closed = []
        for r in range(rows):
            for c in range(cols):
                for _, dr, dc, _ in DIRS[:2]:  # E and N once per pair
                    nb = (r + dr, c + dc)
                    if nb[0] < rows and nb[1] < cols and _edge((r, c), nb) not in open_edges:
                        closed.append(_edge((r, c), nb))
        rng.shuffle(closed)
        for e in closed[:max(0, loops)]:
            open_edges.add(e)
        m = Maze(rows, cols, cell_size, wall_thickness, wall_height, open_edges)
        score = max(0, m.longest_featureless_cells() - max_straight_cells) + max(0, min_dead_ends - len(m.dead_ends()))
        if best is None or score < best_score:
            best, best_score, best_attempt = m, score, attempt
        if score == 0:
            break
    m = best
    assert m.connected_count() == rows * cols, 'isolated cell in maze (internal error)'
    info = {
        'attempt': best_attempt,
        'constraints_satisfied': best_score == 0,
        'loops_requested': loops,
        'cyclomatic_number': m.cyclomatic(),
        'dead_ends': [list(c) for c in m.dead_ends()],
        'junctions': [list(c) for c in m.junctions()],
        'longest_featureless_cells': m.longest_featureless_cells(),
        'longest_featureless_m': round(m.longest_featureless_cells() * cell_size, 3),
        'corridor_clear_width_m': round(m.clearance, 3),
        'all_cells_connected': True,
    }
    return m, info


# ----------------------------------------------------------------------------------------
# SDF
# ----------------------------------------------------------------------------------------
_HEADER = """<?xml version="1.0" ?>
<!-- @COMMENT@ -->
<sdf version="1.10">
  <world name="room_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>@RTF@</real_time_factor>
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
      <render_engine>@ENGINE@</render_engine>
    </plugin>
    <plugin
      filename="gz-sim-imu-system"
      name="gz::sim::systems::Imu">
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
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>@GROUND@ @GROUND@</size>
            </plane>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>@GROUND@ @GROUND@</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.75 0.75 0.75 1</ambient>
            <diffuse>0.75 0.75 0.75 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
"""


def _walls_xml(maze: Maze) -> str:
    links = []
    for name, cx, cy, sx, sy in maze.wall_boxes():
        links.append(f"""      <link name="{name}">
        <pose>{cx:.4f} {cy:.4f} {maze.wall_height / 2.0:.3f} 0 0 0</pose>
        <collision name="collision">
          <geometry><box><size>{sx:.4f} {sy:.4f} {maze.wall_height}</size></box></geometry>
        </collision>
        <visual name="visual">
          <geometry><box><size>{sx:.4f} {sy:.4f} {maze.wall_height}</size></box></geometry>
          <material>
            <ambient>0.5 0.5 0.55 1</ambient>
            <diffuse>0.5 0.5 0.55 1</diffuse>
          </material>
        </visual>
      </link>""")
    return '    <model name="maze_walls">\n      <static>true</static>\n' + '\n'.join(links) + '\n    </model>\n'


# ----------------------------------------------------------------------------------------
# Obstacles (inside corridors)
# ----------------------------------------------------------------------------------------
def _footprint(kind: str, s_along: float, s_across: float) -> Tuple[float, float]:
    """(extent along corridor, extent across corridor) of the COLLISION shape."""
    if kind == 'box':
        return 0.42 * s_along, 0.35 * s_across
    if kind in ('cylinder', 'person'):
        return 0.44 * s_across, 0.44 * s_across  # cylinder r=0.22*s ; person collision r=0.22*scale_r
    if kind == 'vehicle':
        return 0.90 * s_along, 0.515 * s_across
    raise ValueError(f'unknown obstacle type {kind}')


def _obstacle_xml(kind: str, idx: int, x: float, y: float, yaw: float, s1: float, s2: float,
                  s3: float, color_idx: int) -> str:
    amb, diff = _gw.TRAIN_COLORS[color_idx % len(_gw.TRAIN_COLORS)]
    if kind == 'box':
        return _gw.make_box_xml(f'obstacle_box_{idx}', x, y, yaw, round(0.42 * s1, 3), round(0.35 * s2, 3),
                                round(0.50 * s3, 3), amb, diff)
    if kind == 'cylinder':
        return _gw.make_cylinder_xml(f'obstacle_cyl_{idx}', x, y, round(0.22 * s2, 3), round(0.50 * s3, 3), amb, diff)
    if kind == 'person':
        return _gw.make_person_xml(f'obstacle_person_{idx}', x, y, yaw, scale_r=s2, scale_z=s3, amb=amb,
                                   diff=diff, pants_color=_gw.PANTS_COLORS[idx % len(_gw.PANTS_COLORS)])
    return _gw.make_vehicle_xml(f'obstacle_vehicle_{idx}', x, y, yaw, scale_x=s1, scale_y=s2, scale_z=s3,
                                amb=amb, diff=diff)


def _parse_xy(text: str, n: int, label: str) -> Optional[List[float]]:
    text = (text or '').strip()
    if not text:
        return None
    try:
        vals = [float(t) for t in text.replace(';', ',').split(',') if t.strip() != '']
    except ValueError:
        raise ValueError(f'{label}: cannot parse "{text}" as numbers')
    if len(vals) != n:
        raise ValueError(f'{label}: expected {n} comma-separated numbers, got "{text}"')
    return vals


def _parse_cell(text: str, label: str) -> Optional[Cell]:
    v = _parse_xy(text, 2, label)
    return None if v is None else (int(v[0]), int(v[1]))


# ----------------------------------------------------------------------------------------
# Scenario resolution
# ----------------------------------------------------------------------------------------
def resolve_scenario(
    layout: str = 'room', seed: int = 0, special: int = 0, render_engine: str = 'ogre2', rtf: float = 1.0,
    cell_size: float = 1.4, rows: int = 6, cols: int = 6, loops: int = 4, wall_thickness: float = 0.15,
    wall_height: float = 0.8, min_corridor_width: float = 1.2, max_straight_cells: int = 2,
    min_dead_ends: int = 2,
    start: str = '', start_cell: str = '', start_yaw: str = '', goal: str = '', goal_cell: str = '',
    obstacles: int = 0, obstacle_seed: int = 0, obstacle_types: str = 'box,cylinder,person,vehicle',
    block_corridor: bool = False, min_passage: float = 0.85, robot_radius: float = 0.20,
    min_clearance: float = 0.5, grid_res: float = 0.05,
) -> Dict:
    """Build a scenario: SDF text + resolved start pose + goal + validation info. Raises ValueError if invalid."""
    layout = layout.strip().lower()
    if layout not in ('room', 'maze'):
        raise ValueError(f'layout must be room|maze, got "{layout}"')
    obstacles = int(obstacles)
    info: Dict = {'layout': layout, 'seed': int(seed), 'special': int(special), 'obstacles_requested': obstacles,
                  'obstacle_seed': int(obstacle_seed), 'block_corridor': bool(block_corridor)}
    maze: Optional[Maze] = None
    obstacle_records: List[Dict] = []

    # ---- 1. base world -------------------------------------------------------------
    if layout == 'room':
        if obstacles > 0:
            raise ValueError('obstacles:=N is only supported with layout:=maze (room keeps its seeded layout; '
                             'use special:=N for person/vehicle there)')
        sdf = _gw.generate_world_sdf(seed=int(seed), render_engine=render_engine, rtf=rtf, special=int(special))
    else:
        maze, minfo = generate_maze(int(seed), rows, cols, loops, cell_size, wall_thickness, wall_height,
                                    min_corridor_width, max_straight_cells, min_dead_ends)
        cells_list = [
            {'r': r, 'c': c, 'x': round(maze.center((r, c))[0], 4), 'y': round(maze.center((r, c))[1], 4)}
            for (r, c) in maze.cells()
        ]
        adjacency_map = {
            f'{r},{c}': [f'{nb[0]},{nb[1]}' for _, nb, _ in maze.neighbours((r, c))]
            for (r, c) in maze.cells()
        }
        info.update({'rows': rows, 'cols': cols, 'cell_size': cell_size, 'wall_thickness': wall_thickness,
                     'wall_height': wall_height, 'maze': minfo,
                     'cells': cells_list, 'adjacency': adjacency_map,
                     'open_edges': sorted([[list(a), list(b)] for a, b in maze.open_edges])})
        span = max(rows, cols) * cell_size + 2.0
        ground = max(10.0, round(span + 1.0, 1))
        header = (_HEADER.replace('@COMMENT@', f'Auto-generated maze world seed={seed} rows={rows} cols={cols} '
                                               f'cell={cell_size} loops={loops}')
                  .replace('@RTF@', str(rtf)).replace('@ENGINE@', render_engine).replace('@GROUND@', str(ground)))
        sdf = header + _walls_xml(maze) + '@@OBSTACLES@@' + '  </world>\n</sdf>\n'
    base_prims = wg.parse_sdf_primitives(sdf.replace('@@OBSTACLES@@', ''))

    # ---- 2. start / goal (cells or coordinates) -------------------------------------
    sc = _parse_cell(start_cell, 'start_cell')
    gc = _parse_cell(goal_cell, 'goal_cell')
    sxy = _parse_xy(start, 3, 'start (x,y,yaw)')
    gxy = _parse_xy(goal, 2, 'goal (x,y)')
    for label, cell in (('start_cell', sc), ('goal_cell', gc)):
        if cell is not None:
            if maze is None:
                raise ValueError(f'{label} is only meaningful with layout:=maze (use start/goal coordinates for room)')
            if not (0 <= cell[0] < maze.rows and 0 <= cell[1] < maze.cols):
                raise ValueError(f'{label}=({cell[0]},{cell[1]}) outside the {maze.rows}x{maze.cols} grid')
    if sc is not None and sxy is not None:
        raise ValueError('give either start_cell or start, not both')
    if gc is not None and gxy is not None:
        raise ValueError('give either goal_cell or goal, not both')

    goal_xy: Optional[Tuple[float, float]] = None
    if maze is not None and gc is None and gxy is None:
        default_gc = (maze.rows - 1, maze.cols - 1)
        if sc == default_gc:
            default_gc = (0, 0)
        gc = default_gc
    if gc is not None:
        goal_xy = maze.center(gc)
    elif gxy is not None:
        goal_xy = (gxy[0], gxy[1])

    yaw_given = _parse_xy(start_yaw, 1, 'start_yaw')
    if sc is not None or (sxy is None and maze is not None):
        cell = sc if sc is not None else (0, 0)
        cx, cy = maze.center(cell)
        if yaw_given is not None:
            yaw = yaw_given[0]
        else:
            yaw = None
            gcell = gc if gc is not None else (maze.cell_of(*goal_xy) if goal_xy else None)
            if gcell is not None and gcell != cell:
                path = maze.bfs_path(cell, gcell)
                if path and len(path) > 1:
                    d = (path[1][0] - cell[0], path[1][1] - cell[1])
                    yaw = next(y for _, dr, dc, y in DIRS if (dr, dc) == d)
            if yaw is None:
                nbs = maze.neighbours(cell)
                yaw = nbs[0][2] if nbs else 0.0
        start_pose = (cx, cy, yaw)
        info['start_cell'] = list(cell)
    elif sxy is not None:
        start_pose = (sxy[0], sxy[1], sxy[2])
    else:
        start_pose = (0.0, 0.0, yaw_given[0] if yaw_given else 0.0)  # room default, as before
    info['start'] = {'x': start_pose[0], 'y': start_pose[1], 'yaw': start_pose[2]}
    if gc is not None:
        info['goal_cell'] = list(gc)

    # ---- 3. obstacles inside corridors ------------------------------------------------
    if maze is not None and obstacles > 0:
        obstacle_records, obs_xml = _place_obstacles(
            maze, base_prims, start_pose, goal_xy, obstacles, int(obstacle_seed), obstacle_types, min_passage,
            robot_radius, grid_res)
        sdf = sdf.replace('@@OBSTACLES@@', obs_xml)
    else:
        sdf = sdf.replace('@@OBSTACLES@@', '')
    info['obstacles'] = obstacle_records
    info['obstacles_placed'] = len(obstacle_records)
    prims = wg.parse_sdf_primitives(sdf)

    # ---- 4. validation of start / goal ---------------------------------------------------
    problems = []
    for label, xy in (('start', start_pose[:2]), ('goal', goal_xy)):
        if xy is None:
            continue
        cl = wg.clearance(xy[0], xy[1], prims)
        info[f'{label}_clearance_m'] = round(float(cl), 3)
        if cl < min_clearance:
            problems.append(f'{label} ({xy[0]:.3f},{xy[1]:.3f}) is only {cl:.3f} m from a wall/obstacle '
                            f'(need >= {min_clearance} m)')
        if maze is not None and maze.cell_of(*xy) is None:
            problems.append(f'{label} ({xy[0]:.3f},{xy[1]:.3f}) is outside the maze')
    if problems:
        raise ValueError('; '.join(problems))

    grid = wg.WorldGrid(prims, res=grid_res, margin=0.3)
    blocked = grid.inflated(robot_radius)
    info['robot_radius_used_m'] = robot_radius
    if goal_xy is not None:
        info['goal'] = {'x': goal_xy[0], 'y': goal_xy[1]}
        res = grid.shortest_path(blocked, start_pose[:2], goal_xy)
        if res is None:
            raise ValueError(f'goal ({goal_xy[0]:.3f},{goal_xy[1]:.3f}) is NOT reachable from start '
                             f'({start_pose[0]:.3f},{start_pose[1]:.3f}) with robot_radius={robot_radius} m')
        info['shortest_path_m'] = round(res['smooth_len_m'], 3)
        info['shortest_path_grid8_m'] = round(res['raw_len_m'], 3)
        if maze is not None:
            cpath = maze.bfs_path(maze.cell_of(*start_pose[:2]), maze.cell_of(*goal_xy))
            info['shortest_path_cells'] = [list(c) for c in cpath]
            info['shortest_path_centerline_m'] = round((len(cpath) - 1) * maze.cell_size, 3)
        info['_smooth_path'] = [[round(x, 3), round(y, 3)] for x, y in res['smooth_path']]
    info['start_pose'] = info['start']
    info['goal_pose'] = info.get('goal')
    info['shortest_path_length_m'] = info.get('shortest_path_m')
    info['sdf_sha256'] = hashlib.sha256(sdf.encode('utf-8')).hexdigest()
    return {'sdf': sdf, 'info': info, 'start': start_pose, 'goal': goal_xy, 'maze': maze, 'prims': prims}


def _place_obstacles(maze: Maze, base_prims: List[Dict], start_pose, goal_xy, n: int, seed: int,
                     types_csv: str, min_passage: float, robot_radius: float, grid_res: float):
    rng = random.Random(f'obstacles:{seed}')
    types = [t.strip() for t in types_csv.split(',') if t.strip()]
    for t in types:
        if t not in ('box', 'cylinder', 'person', 'vehicle'):
            raise ValueError(f'unknown obstacle type "{t}"')
    if not types:
        raise ValueError('obstacle_types is empty')
    start_cell = maze.cell_of(*start_pose[:2])
    goal_cell = maze.cell_of(*goal_xy) if goal_xy else None
    path_cells = set(maze.bfs_path(start_cell, goal_cell)) if goal_cell else set()

    cand = []
    for cell in maze.cells():
        if cell in (start_cell, goal_cell):
            continue
        names = sorted(nm for nm, _, _ in maze.neighbours(cell))
        if names == ['E', 'W'] or names == ['N', 'S']:
            cand.append((cell, 'x' if names == ['E', 'W'] else 'y'))
    rng.shuffle(cand)
    on_path = [c for c in cand if c[0] in path_cells]
    off_path = [c for c in cand if c[0] not in path_cells]
    half = (n + 1) // 2
    order = on_path[:half] + off_path + on_path[half:]
    kinds = list(types)
    rng.shuffle(kinds)
    max_width = maze.clearance - min_passage
    if max_width <= 0.1:
        raise ValueError(f'corridor clear width {maze.clearance:.2f} m leaves < 0.1 m obstacle width after '
                         f'reserving min_passage={min_passage} m')

    placed: List[Dict] = []
    xml_parts: List[str] = []
    used_cells: List[Cell] = []
    prims_now = list(base_prims)
    k = 0
    for cell, axis in order:
        if len(placed) >= n:
            break
        if any(abs(cell[0] - u[0]) + abs(cell[1] - u[1]) <= 1 for u in used_cells):
            continue  # keep obstacles >= 2 cells apart (single class per camera view, lane stays open)
        kind = kinds[k % len(kinds)]
        s1 = round(rng.uniform(0.92, 1.08), 3)
        s2 = round(rng.uniform(0.92, 1.08), 3)
        s3 = round(rng.uniform(0.92, 1.08), 3)
        along, across = _footprint(kind, s1, s2)
        if across > max_width:  # shrink across-scale to fit the lane limit
            s2 = round(s2 * max_width / across * 0.999, 3)
            along, across = _footprint(kind, s1, s2)
        if s2 < 0.6:
            continue
        cx, cy = maze.center(cell)
        slack = maze.clearance - across - min_passage  # >= 0 : spare room beyond the reserved lane
        gap = rng.uniform(0.0, max(0.0, slack))
        d = (maze.clearance - across) / 2.0 - gap  # obstacle-centre offset from corridor centreline
        lat = rng.choice([-1.0, 1.0]) * d
        x, y = (cx, cy + lat) if axis == 'x' else (cx + lat, cy)
        yaw = 0.0 if axis == 'x' else math.pi / 2.0
        if kind == 'person':
            yaw = round(rng.uniform(-math.pi, math.pi), 3)
        idx = len(placed) + 1
        xml = _obstacle_xml(kind, idx, round(x, 3), round(y, 3), yaw, s1, s2, s3, idx - 1 + k)
        trial = prims_now + wg.parse_sdf_primitives('<sdf><world name="w">' + xml + '</world></sdf>')
        grid = wg.WorldGrid(trial, res=grid_res, margin=0.3)
        reach = grid.reachable(grid.inflated(robot_radius), start_pose[:2])
        ok = True
        for c in maze.cells():
            iy, ix = grid.cell(*maze.center(c))
            if not reach[iy, ix]:
                ok = False
                break
        if ok and goal_xy is not None:
            iy, ix = grid.cell(*goal_xy)
            ok = bool(reach[iy, ix])
        if not ok:
            continue
        prims_now = trial
        used_cells.append(cell)
        k += 1
        xml_parts.append(xml)
        placed.append({'name': xml.split('model name="')[1].split('"')[0], 'type': kind, 'cell': list(cell),
                       'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3), 'along_m': round(along, 3),
                       'width_m': round(across, 3), 'scales': [s1, s2, s3],
                       'far_lane_m': round(maze.clearance - across - gap, 3)})
    return placed, '\n'.join(xml_parts) + '\n'


# ----------------------------------------------------------------------------------------
# Preview PNG
# ----------------------------------------------------------------------------------------
def render_preview(sc: Dict, out_path: str, px_per_m: int = 90) -> str:
    import os
    from PIL import Image, ImageDraw

    maze: Optional[Maze] = sc['maze']
    prims = sc['prims']
    info = sc['info']
    xmin, ymin, xmax, ymax = wg.world_bounds(prims, margin=0.35)
    W = int((xmax - xmin) * px_per_m)
    H = int((ymax - ymin) * px_per_m)
    top = 46
    img = Image.new('RGB', (max(W, 640), H + top), (245, 245, 245))
    d = ImageDraw.Draw(img)

    def P(x, y):
        return ((x - xmin) * px_per_m, top + (ymax - y) * px_per_m)

    if maze is not None:
        dead = {tuple(c) for c in info['maze']['dead_ends']}
        for cell in maze.cells():
            cx, cy = maze.center(cell)
            h = maze.cell_size / 2.0
            a, b = P(cx - h, cy + h), P(cx + h, cy - h)
            d.rectangle([a, b], fill=(255, 244, 205) if cell in dead else (252, 252, 252), outline=(215, 215, 215))
            d.text((a[0] + 4, a[1] + 3), f'{cell[0]},{cell[1]}', fill=(120, 120, 120))
    if info.get('_smooth_path'):
        d.line([P(x, y) for x, y in info['_smooth_path']], fill=(40, 110, 230), width=3)
    colors = {'obstacle_box': (230, 140, 40), 'obstacle_cyl': (40, 160, 110),
              'obstacle_person': (200, 40, 40), 'obstacle_vehicle': (120, 60, 170)}
    for p in prims:
        col = (70, 70, 80)
        for key, cc in colors.items():
            if p['name'].startswith(key):
                col = cc
        if p['kind'] == 'cyl':
            a, b = P(p['x'] - p['r'], p['y'] + p['r']), P(p['x'] + p['r'], p['y'] - p['r'])
            d.ellipse([a, b], fill=col, outline=(0, 0, 0))
        else:
            c, s = math.cos(p['yaw']), math.sin(p['yaw'])
            hx, hy = p['sx'] / 2, p['sy'] / 2
            poly = [P(p['x'] + u * c - v * s, p['y'] + u * s + v * c)
                    for u, v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]
            d.polygon(poly, fill=col, outline=(0, 0, 0))
    st = sc['start']
    a = P(st[0], st[1])
    d.ellipse([a[0] - 9, a[1] - 9, a[0] + 9, a[1] + 9], fill=(40, 200, 80), outline=(0, 90, 0))
    d.line([a, P(st[0] + 0.45 * math.cos(st[2]), st[1] + 0.45 * math.sin(st[2]))], fill=(0, 90, 0), width=4)
    if sc['goal'] is not None:
        g = P(*sc['goal'])
        d.ellipse([g[0] - 9, g[1] - 9, g[0] + 9, g[1] + 9], fill=(230, 40, 40), outline=(120, 0, 0))
    title = f"layout={info['layout']} seed={info['seed']}"
    if maze is not None:
        mi = info['maze']
        title += (f"  cell={maze.cell_size}m clear={mi['corridor_clear_width_m']}m loops={mi['cyclomatic_number']}"
                  f" dead_ends={len(mi['dead_ends'])}")
    d.text((8, 6), title, fill=(0, 0, 0))
    line2 = f"start=({st[0]:.2f},{st[1]:.2f},yaw {st[2]:.2f}) green"
    if sc['goal'] is not None:
        line2 += f"  goal=({sc['goal'][0]:.2f},{sc['goal'][1]:.2f}) red  shortest={info.get('shortest_path_m')} m (blue)"
    d.text((8, 22), line2, fill=(0, 0, 0))
    d.text((8, 34), 'cell label = row,col (row grows +y north, col grows +x east); yellow = dead end; '
                    'orange box / green cyl / red person / purple vehicle', fill=(90, 90, 90))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    return out_path


def info_to_json(info: Dict) -> str:
    return json.dumps({k: v for k, v in info.items() if not k.startswith('_')}, indent=2)
