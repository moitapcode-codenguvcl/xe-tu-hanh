"""Fast tests for the city graph and multi-stop ordering (pure Python)."""

import time

from xe_tu_hanh.city_world import build_city, START_CELL
from xe_tu_hanh.route_planner import plan_trip
from xe_tu_hanh.world_geometry import parse_sdf_primitives

CITY = build_city()
ADJ = CITY['info']['adjacency']
POI = {p['id']: p for p in CITY['info']['pois']}
START = f'{START_CELL[0]},{START_CELL[1]}'


def stops(*spec):
    """spec items: (id, level, bump_seq); selection order = list order."""
    return [{'id': i, 'cat': POI[i]['category'], 'cell': POI[i]['cell'], 'sel_seq': n + 1,
             'level': lvl, 'bump_seq': b} for n, (i, lvl, b) in enumerate(spec)]


def test_city_shape_and_connectivity():
    info = CITY['info']
    cats = [p['category'] for p in info['pois']]
    assert (cats.count('hospital'), cats.count('school'), cats.count('work'), cats.count('home')) == (2, 2, 6, 6)
    obs = info.get('obstacles', [])
    assert len(obs) >= 6
    assert {o['kind'] for o in obs} == {'person', 'vehicle'}
    b_prims = [p for p in parse_sdf_primitives(CITY['sdf']) if p['kind'] == 'box' and p['name'] == 'city_buildings']
    assert len(b_prims) == 29  # 25 city building blocks + 4 boundary walls
    assert '<visual name="pole">' not in CITY['sdf']  # no low poles blocking LiDAR at POI flags
    assert len(ADJ) == len(info['cells']) and START in ADJ
    for p in info['pois']:
        assert plan_trip(ADJ, START, stops((p['id'], 0, 0)), 'normal') is not None


def test_normal_follows_selection_order():
    r = plan_trip(ADJ, START, stops(('nd6', 0, 0), ('bv1', 0, 0), ('cl1', 0, 0)), 'normal')
    assert r['next'] == 'nd6'
    assert set(r['order']) == {'nd6', 'bv1', 'cl1'}


def test_normal_pass_through_counts_as_visit():
    # a stop lying on the street between start and the target is visited on the way
    mid = plan_trip(ADJ, START, stops(('cl6', 0, 0)), 'normal')['path'][3]
    fake = {'id': 'x', 'cat': 'work', 'cell': mid, 'sel_seq': 2, 'level': 0, 'bump_seq': 0}
    s = stops(('cl6', 0, 0)) + [fake]
    order = plan_trip(ADJ, START, s, 'normal')['order']
    assert order == ['x', 'cl6']
    assert plan_trip(ADJ, START, s, 'emergency')['order'] == ['cl6', 'x']


def test_priority_level_beats_category():
    s = stops(('bv2', 0, 0), ('nd3', 0, 0))
    s[1]['level'], s[1]['bump_seq'] = 3, 5
    assert plan_trip(ADJ, START, s, 'priority')['next'] == 'nd3'


def test_priority_urgent_category_first_when_equal():
    r = plan_trip(ADJ, START, stops(('nd6', 0, 0), ('th1', 0, 0)), 'priority')
    assert r['order'][0] == 'th1' or r['order'] == ['th1', 'nd6']


def test_emergency_strict_order():
    s = stops(('nd3', 0, 0), ('cl1', 0, 0), ('th2', 0, 0), ('bv1', 0, 0))
    assert plan_trip(ADJ, START, s, 'emergency')['order'] == ['th2', 'bv1', 'nd3', 'cl1']
    s[0]['level'], s[0]['bump_seq'] = 1, 7  # boosted anywhere goes first
    s[1]['level'], s[1]['bump_seq'] = 1, 9  # boosted later, same level -> before nd3
    assert plan_trip(ADJ, START, s, 'emergency')['order'][:2] == ['cl1', 'nd3']


def test_new_hospital_jumps_ahead_in_emergency():
    s = stops(('cl1', 0, 0), ('nd1', 0, 0), ('bv2', 0, 0))
    assert plan_trip(ADJ, START, s, 'emergency')['next'] == 'bv2'


def test_priority_convenient_detour_with_multiple_stops():
    # cl3 (8,6) is right next to start (10,10) on the way toward bv1 (8,2) and th2 (16,4);
    # priority mode visits cl3 en-route, while emergency visits bv1 and th2 strictly first.
    s = stops(('cl3', 0, 0), ('bv1', 0, 0), ('th2', 0, 0), ('nd6', 0, 0))
    p_ord = plan_trip(ADJ, START, s, 'priority')['order']
    e_ord = plan_trip(ADJ, START, s, 'emergency')['order']
    assert p_ord.index('cl3') < p_ord.index('th2')
    assert e_ord[:2] == ['bv1', 'th2']


def test_many_stops_is_fast():
    ids = [p['id'] for p in CITY['info']['pois']]
    t = time.time()
    r = plan_trip(ADJ, START, stops(*[(i, 0, 0) for i in ids]), 'priority')
    assert len(r['order']) == 16 and time.time() - t < 0.25
