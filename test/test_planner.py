"""Fast planner tests (pure Python, no Gazebo, runs in ~1 second)."""

import math

import pytest
from xe_tu_hanh.gen_world import generate_world_sdf
from xe_tu_hanh.maze_world import resolve_scenario
from xe_tu_hanh.world_geometry import (
    nearest_cell,
    path_length,
    plan_cell_path,
    plan_world_path,
    polyline_length,
)


def _graph(seed):
    sc = resolve_scenario(seed=seed, layout='maze', start_cell='0,0', goal_cell='5,5')
    info = sc['info']
    cells = {f"{c['r']},{c['c']}": (c['x'], c['y']) for c in info['cells']}
    return info, cells, info['adjacency']


@pytest.mark.parametrize('seed', [0, 1, 7])
def test_route_matches_reference_shortest_path(seed):
    info, cells, adj = _graph(seed)
    route = plan_cell_path(adj, '0,0', '5,5')
    assert route is not None and route[0] == '0,0' and route[-1] == '5,5'
    assert len(route) == len(info['shortest_path_cells'])
    for a, b in zip(route[:-1], route[1:]):  # every step moves through an open wall
        assert b in adj[a]


def test_route_length_and_nearest_cell():
    _, cells, adj = _graph(0)
    route = plan_cell_path(adj, '0,0', '5,5')
    assert path_length(cells, route) == pytest.approx((len(route) - 1) * 1.4)
    assert nearest_cell(cells, -3.4, -3.6) == '0,0'
    assert nearest_cell(cells, 3.5, 3.4) == '5,5'


def test_room_world_shortest_path():
    sdf_xml = generate_world_sdf(seed=0)
    pts = plan_world_path(sdf_xml, (0.0, 0.0), (2.8, 2.8))
    assert pts is not None and len(pts) >= 2
    assert math.hypot(pts[0][0] - 0.0, pts[0][1] - 0.0) < 0.25
    assert math.hypot(pts[-1][0] - 2.8, pts[-1][1] - 2.8) < 0.25
    total = polyline_length(pts)
    straight = math.hypot(2.8, 2.8)
    assert straight <= total < straight * 1.6


def test_unreachable_and_trivial():
    assert plan_cell_path({'a': [], 'b': []}, 'a', 'b') is None
    assert plan_cell_path({'a': []}, 'a', 'a') == ['a']
    assert math.isclose(path_length({'a': (0, 0)}, ['a']), 0.0)
