#!/usr/bin/env python3
"""Self-contained city world generator: SDF world, POI list, street obstacles, and cell graph."""

import json
import math
from typing import Dict, List, Tuple

BLOCK, PERIOD, BUILDING_H, WALL_H, WALL_T = 3, 4, 1.2, 0.8, 0.15

POIS: List[Tuple[str, str, str, int, int]] = [
    ('bv1', 'Bệnh viện 1', 'hospital', 8, 2),
    ('bv2', 'Bệnh viện 2', 'hospital', 16, 14),
    ('th1', 'Trường 1', 'school', 2, 12),
    ('th2', 'Trường 2', 'school', 18, 4),
    ('cl1', 'Chỗ làm 1', 'work', 0, 6),
    ('cl2', 'Chỗ làm 2', 'work', 4, 18),
    ('cl3', 'Chỗ làm 3', 'work', 10, 8),
    ('cl4', 'Chỗ làm 4', 'work', 12, 2),
    ('cl5', 'Chỗ làm 5', 'work', 14, 20),
    ('cl6', 'Chỗ làm 6', 'work', 20, 12),
    ('nd1', 'Nhà 1', 'home', 0, 16),
    ('nd2', 'Nhà 2', 'home', 6, 0),
    ('nd3', 'Nhà 3', 'home', 10, 16),
    ('nd4', 'Nhà 4', 'home', 14, 8),
    ('nd5', 'Nhà 5', 'home', 16, 18),
    ('nd6', 'Nhà 6', 'home', 20, 8),
]
START_CELL = (12, 12)

STREET_OBSTACLES: List[Tuple[str, str, int, int, str, float, float]] = [
    ('xe_1', 'vehicle', 12, 10, 'x', +0.26, math.pi),
    ('nguoi_1', 'person', 12, 6, 'x', -0.26, 0.0),
    ('xe_2', 'vehicle', 8, 6, 'x', -0.26, 0.0),
    ('nguoi_2', 'person', 6, 12, 'y', +0.26, math.pi / 2.0),
    ('nguoi_3', 'person', 16, 10, 'x', +0.26, -math.pi / 2.0),
    ('xe_3', 'vehicle', 8, 14, 'x', +0.26, math.pi),
    ('xe_4', 'vehicle', 4, 10, 'x', -0.26, 0.0),
    ('nguoi_4', 'person', 14, 12, 'y', -0.26, -math.pi / 2.0),
]

_POI_COLORS = {'hospital': '0.9 0.1 0.1', 'school': '0.95 0.8 0.1', 'work': '0.15 0.4 0.9', 'home': '0.15 0.7 0.3'}
_TRAIN_COLORS = ('0.25 0.65 0.35 1', '0.75 0.30 0.30 1', '0.30 0.50 0.75 1', '0.65 0.35 0.65 1', '0.20 0.68 0.68 1')
_PANTS_COLORS = ('0.18 0.22 0.32 1', '0.22 0.22 0.24 1', '0.28 0.20 0.15 1', '0.15 0.28 0.25 1')

_WORLD_HEADER = """<?xml version="1.0" ?>
<sdf version="1.10">
  <world name="room_world">
    <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>@RTF@</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>@ENGINE@</render_engine></plugin>
    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.8 0.8 0.8 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <attenuation><range>100</range><constant>0.9</constant><linear>0.01</linear><quadratic>0.001</quadratic></attenuation>
      <direction>-0.3 0.2 -0.9</direction>
    </light>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>@GROUND@ @GROUND@</size></plane></geometry></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>@GROUND@ @GROUND@</size></plane></geometry>
        <material><ambient>0.75 0.75 0.75 1</ambient><diffuse>0.75 0.75 0.75 1</diffuse></material></visual>
    </link></model>
"""


def is_street(r: int, c: int) -> bool:
    return r % PERIOD == 0 or c % PERIOD == 0


def _vis(name: str, pose: str, geom: str, rgba: str) -> str:
    return (f'<visual name="{name}"><pose>{pose}</pose><geometry>{geom}</geometry>'
            f'<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse></material></visual>')


def _box_link(name: str, x: float, y: float, sx: float, sy: float, h: float, rgb: str) -> str:
    geom = f'<box><size>{sx:.3f} {sy:.3f} {h}</size></box>'
    return (f'      <link name="{name}"><pose>{x:.3f} {y:.3f} {h / 2:.3f} 0 0 0</pose>'
            f'<collision name="c"><geometry>{geom}</geometry></collision>{_vis("v", "0 0 0 0 0 0", geom, rgb + " 1")}</link>')


def _poi_link(pid: str, cat: str, x: float, y: float) -> str:
    rgba = _POI_COLORS[cat] + ' 1'
    return (f'      <link name="{pid}"><pose>{x:.3f} {y:.3f} 0 0 0 0</pose>'
            f'{_vis("pad", "0 0 0.001 0 0 0", "<cylinder><radius>0.44</radius><length>0.002</length></cylinder>", rgba)}'
            f'{_vis("beacon", "0 0 1.85 0 0 0", "<cylinder><radius>0.18</radius><length>0.30</length></cylinder>", rgba)}</link>')


def _person_xml(name: str, x: float, y: float, yaw: float, rgba: str, pants: str) -> str:
    parts = [
        '<collision name="c"><pose>0 0 0.483 0 0 0</pose><geometry><cylinder><radius>0.176</radius><length>0.966</length></cylinder></geometry></collision>',
        _vis('belt', '0 0 0.399 0 0 0', '<cylinder><radius>0.143</radius><length>0.048</length></cylinder>', '0.12 0.12 0.12 1'),
        _vis('torso', '0 0 0.674 0 0 0', '<cylinder><radius>0.14</radius><length>0.551</length></cylinder>', rgba),
        _vis('head', '0 0 1.045 0 0 0', '<sphere><radius>0.1</radius></sphere>', '0.92 0.76 0.62 1'),
    ]
    for side, sgn in (('left', 1), ('right', -1)):
        parts.extend([
            _vis(f'{side}_leg', f'0 {sgn * 0.066} 0.2 0 0 0', '<cylinder><radius>0.058</radius><length>0.399</length></cylinder>', pants),
            _vis(f'{side}_shoe', f'0.02 {sgn * 0.066} 0.024 0 0 0', '<box><size>0.128 0.076 0.048</size></box>', '0.12 0.12 0.12 1'),
            _vis(f'{side}_arm', f'0 {sgn * 0.171} 0.686 0 0 0', '<cylinder><radius>0.036</radius><length>0.475</length></cylinder>', rgba),
        ])
    return f'    <model name="{name}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose><link name="link">{"".join(parts)}</link></model>'


def _vehicle_xml(name: str, x: float, y: float, yaw: float, rgba: str) -> str:
    parts = [
        '<collision name="c"><pose>0 0 0.158 0 0 0</pose><geometry><box><size>0.648 0.334 0.315</size></box></geometry></collision>',
        _vis('chassis', '0 0 0.117 0 0 0', '<box><size>0.648 0.292 0.162</size></box>', rgba),
        _vis('cabin', '-0.03 0 0.256 0 0 0', '<box><size>0.346 0.26 0.117</size></box>', rgba),
        _vis('windows', '-0.03 0 0.256 0 0 0', '<box><size>0.36 0.27 0.068</size></box>', '0.15 0.22 0.30 1'),
        _vis('front_lights', '0.329 0 0.117 0 0 0', '<box><size>0.02 0.219 0.062</size></box>', '0.95 0.92 0.70 1'),
        _vis('rear_lights', '-0.329 0 0.117 0 0 0', '<box><size>0.02 0.219 0.062</size></box>', '0.85 0.20 0.15 1'),
    ]
    wgeom, hgeom = '<cylinder><radius>0.081</radius><length>0.042</length></cylinder>', '<cylinder><radius>0.045</radius><length>0.047</length></cylinder>'
    for tag, wx, wy in (('fl', 0.194, 0.161), ('fr', 0.194, -0.161), ('rl', -0.194, 0.161), ('rr', -0.194, -0.161)):
        pose = f'{wx} {wy} 0.081 1.570796 0 0'
        parts.extend([_vis(f'wheel_{tag}', pose, wgeom, '0.12 0.12 0.14 1'), _vis(f'hub_{tag}', pose, hgeom, '0.85 0.85 0.88 1')])
    return f'    <model name="{name}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose><link name="link">{"".join(parts)}</link></model>'


def build_city(rows: int = 21, cols: int = 21, cell_size: float = 1.4, rtf: float = 2.0,
               render_engine: str = 'ogre2', with_obstacles: bool = True) -> Dict:
    x0, y0 = -cols * cell_size / 2.0, -rows * cell_size / 2.0
    center = lambda r, c: (x0 + (c + 0.5) * cell_size, y0 + (r + 0.5) * cell_size)

    street = {(r, c) for r in range(rows) for c in range(cols) if is_street(r, c)}
    sorted_street = sorted(street)
    cells = [{'r': r, 'c': c, 'x': round(center(r, c)[0], 4), 'y': round(center(r, c)[1], 4)} for r, c in sorted_street]
    adjacency = {
        f'{r},{c}': [f'{r + dr},{c + dc}' for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)) if (r + dr, c + dc) in street]
        for r, c in sorted_street
    }

    bsize = BLOCK * cell_size - 0.36
    links = [
        _box_link(f'b_{br}_{bc}', *center(br + 1, bc + 1), bsize, bsize, BUILDING_H,
                  f'{0.45 + 0.1 * ((br // PERIOD + bc // PERIOD) % 3):.2f} {0.45 + 0.1 * ((br // PERIOD + bc // PERIOD) % 3):.2f} 0.55')
        for br in range(1, rows - 1, PERIOD) for bc in range(1, cols - 1, PERIOD)
    ]
    w, h = cols * cell_size, rows * cell_size
    for name, x, y, sx, sy in (('wall_s', 0.0, y0, w + WALL_T, WALL_T), ('wall_n', 0.0, -y0, w + WALL_T, WALL_T),
                               ('wall_w', x0, 0.0, WALL_T, h + WALL_T), ('wall_e', -x0, 0.0, WALL_T, h + WALL_T)):
        links.append(_box_link(name, x, y, sx, sy, WALL_H, '0.3 0.3 0.35'))
    buildings = '    <model name="city_buildings"><static>true</static>\n' + '\n'.join(links) + '\n    </model>\n'

    pois, poi_links = [], []
    for pid, name, cat, r, c in POIS:
        assert (r, c) in street, f'POI {pid} not on a street'
        x, y = center(r, c)
        pois.append({'id': pid, 'name': name, 'category': cat, 'cell': f'{r},{c}', 'x': round(x, 4), 'y': round(y, 4)})
        poi_links.append(_poi_link(pid, cat, x, y))
    poi_model = '    <model name="city_pois"><static>true</static>\n' + '\n'.join(poi_links) + '\n    </model>\n'

    obs_xml, obstacles_info = [], []
    if with_obstacles:
        for idx, (oname, kind, r, c, axis, lat, yaw) in enumerate(STREET_OBSTACLES):
            if (r, c) not in street:
                continue
            cx, cy = center(r, c)
            ox, oy = (round(cx, 3), round(cy + lat, 3)) if axis == 'x' else (round(cx + lat, 3), round(cy, 3))
            ryaw, rgba = round(yaw, 3), _TRAIN_COLORS[idx % len(_TRAIN_COLORS)]
            if kind == 'person':
                obs_xml.append(_person_xml(f'obstacle_person_{idx + 1}', ox, oy, ryaw, rgba, _PANTS_COLORS[idx % len(_PANTS_COLORS)]))
                obstacles_info.append({'name': oname, 'type': 'person', 'kind': 'person', 'cell': f'{r},{c}', 'x': ox, 'y': oy, 'yaw': ryaw, 'r': 0.16})
            else:
                obs_xml.append(_vehicle_xml(f'obstacle_vehicle_{idx + 1}', ox, oy, ryaw, rgba))
                obstacles_info.append({'name': oname, 'type': 'vehicle', 'kind': 'vehicle', 'cell': f'{r},{c}', 'x': ox, 'y': oy, 'yaw': ryaw, 'sx': 0.65, 'sy': 0.34})

    ground = max(10.0, round(max(w, h) + 3.0, 1))
    sdf = (_WORLD_HEADER.replace('@RTF@', str(rtf)).replace('@ENGINE@', render_engine).replace('@GROUND@', str(ground))
           + buildings + poi_model + '\n'.join(obs_xml) + '\n  </world>\n</sdf>\n')
    sx, sy = center(*START_CELL)
    info = {
        'layout': 'maze', 'city': True, 'rows': rows, 'cols': cols, 'cell_size': cell_size,
        'cells': cells, 'adjacency': adjacency, 'pois': pois, 'start_cell': list(START_CELL),
        'start': {'x': sx, 'y': sy, 'yaw': 0.0}, 'start_pose': {'x': sx, 'y': sy, 'yaw': 0.0},
        'goal_pose': None, 'obstacles': obstacles_info,
    }
    return {'sdf': sdf, 'info': info, 'start': (sx, sy, 0.0)}


def info_to_json(info: Dict) -> str:
    return json.dumps(info, separators=(',', ':'))
