"""Fast planner and geometry tests on the city graph (pure Python)."""

import math
import pytest

from xe_tu_hanh.city_world import build_city
from xe_tu_hanh.world_geometry import (
    nearest_cell,
    normalize_angle,
    path_length,
    plan_cell_path,
    polyline_length,
    quat_to_yaw,
    yaw_to_quat,
)

CITY = build_city()
INFO = CITY['info']
CELLS = {f"{c['r']},{c['c']}": (c['x'], c['y']) for c in INFO['cells']}
ADJ = INFO['adjacency']


@pytest.mark.parametrize('a,b', [('0,0', '20,20'), ('12,12', '8,2'), ('16,14', '2,12')])
def test_city_cell_shortest_path(a, b):
    route = plan_cell_path(ADJ, a, b)
    assert route is not None and route[0] == a and route[-1] == b
    for u, v in zip(route[:-1], route[1:]):
        assert v in ADJ[u]


def test_route_length_and_nearest_cell():
    route = plan_cell_path(ADJ, '0,0', '0,8')
    assert route is not None and len(route) == 9
    assert path_length(CELLS, route) == pytest.approx(8 * 1.4)
    assert polyline_length([CELLS[k] for k in route]) == pytest.approx(8 * 1.4)
    cx, cy = CELLS['12,12']
    assert nearest_cell(CELLS, cx + 0.1, cy - 0.1) == '12,12'


def test_angle_and_quat_helpers():
    for yaw in (-2.5, -0.4, 0.0, 1.2, 3.0):
        assert quat_to_yaw(*yaw_to_quat(yaw)) == pytest.approx(yaw, abs=1e-6)
    assert normalize_angle(3.0 * math.pi) == pytest.approx(-math.pi, abs=1e-6) or \
        normalize_angle(3.0 * math.pi) == pytest.approx(math.pi, abs=1e-6)


def test_unreachable_and_trivial():
    assert plan_cell_path({'a': [], 'b': []}, 'a', 'b') is None
    assert plan_cell_path({'a': []}, 'a', 'a') == ['a']
    assert math.isclose(path_length({'a': (0.0, 0.0)}, ['a']), 0.0)
