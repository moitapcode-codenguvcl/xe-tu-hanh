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


def test_dynamic_pose_overrides_stale_odom_after_reset():
    import json
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    import rclpy
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    from xe_tu_hanh.avoid_obstacle import AvoidObstacleNode

    rclpy.init()
    try:
        node = AvoidObstacleNode()
        node.maze_graph_loaded = True
        node.maze_start_pose = (-3.5, -3.5, 0.0)
        node.goal_world_xy = (3.5, 3.5)

        # Simulate stale wheel odometry still reporting (7.0, 7.0) -> world (3.5, 3.5)
        odom = Odometry()
        odom.pose.pose.position.x = 7.0
        odom.pose.pose.position.y = 7.0
        odom.pose.pose.orientation.w = 1.0
        node.on_odom(odom)

        # User clicks Reset -> teleported back to (-3.5, -3.5)
        node.on_control_cmd(
            String(data=json.dumps({'action': 'set_start', 'x': -3.5, 'y': -3.5, 'yaw': 0.0}))
        )
        assert node.goal_reached is False
        assert node._get_world_pose()[:2] == pytest.approx((-3.5, -3.5))

        # Stale odom arrives immediately after reset -> must NOT trigger goal_reached or jump pose
        node.on_odom(odom)
        assert node.goal_reached is False
        assert node._get_world_pose()[:2] == pytest.approx((-3.5, -3.5))

        # Gazebo /world/dynamic_pose updates as robot drives to (-3.5, -1.3) while odom says (7.0, 9.2)
        node.pose_hold_until_wall = 0.0
        tf_msg = TFMessage()
        tr = TransformStamped()
        tr.transform.translation.x = -3.5
        tr.transform.translation.y = -1.3
        tr.transform.rotation.w = 1.0
        tf_msg.transforms.append(tr)
        node.on_dynamic_pose(tf_msg)
        assert node._get_world_pose()[:2] == pytest.approx((-3.5, -1.3))
        node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_control_panel_run_history_and_waypoints_and_manual_jog():
    import rclpy
    from std_msgs.msg import Bool
    from xe_tu_hanh.control_panel import ControlPanelNode

    rclpy.init()
    try:
        panel = ControlPanelNode()
        panel.send_goal_world(0.7, -3.5)
        panel.enqueue_waypoint(3.5, 3.5, 'ô (5,5)')
        assert len(panel.waypoint_queue) == 1

        # Simulate robot driving 4.2m along a 4.2m optimal route and reaching leg 1 goal
        panel.optimal_m = 4.2
        panel.travelled_m = 4.2
        panel.trail_world_pts = [(-3.5, -3.5), (0.7, -3.5)]
        panel._on_reached(Bool(data=True))

        assert len(panel.run_history) == 1
        assert panel.run_history[0]['eff'] == pytest.approx(100.0)
        assert len(panel.prev_trail_world_pts) == 2

        # Advance waypoint timer -> next waypoint (3.5, 3.5) should pop automatically
        panel.next_waypoint_ready_at = 0.01
        panel.update_robot_pose_from_tf()
        assert len(panel.waypoint_queue) == 0
        assert panel.goal_world_xy == pytest.approx((3.5, 3.5))

        # Test manual WASD jog auto-pauses autonomous mode
        panel.send_manual_jog(0.32, 0.0, duration=0.2)
        assert panel.paused is True
        panel.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
