#!/usr/bin/env python3
"""Trip manager (`goal_manager`): multi-stop planning on the city cell graph."""

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray
from xe_tu_hanh.route_planner import MAX_LEVEL, MODES, plan_trip
from xe_tu_hanh.world_geometry import nearest_cell

ARRIVE_TOL_SQ = 0.65 * 0.65
CAT_RGB = {
    'hospital': (0.9, 0.1, 0.1),
    'school': (0.95, 0.8, 0.1),
    'work': (0.15, 0.4, 0.9),
    'home': (0.15, 0.7, 0.3),
}


class GoalManagerNode(Node):
    """Plans the visiting order and feeds `/goal` one stop at a time."""

    def __init__(self) -> None:
        super().__init__('goal_manager')
        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('world_frame', 'world')
        self.start_x = float(self.get_parameter('start_x').value)
        self.start_y = float(self.get_parameter('start_y').value)
        self.start_yaw = float(self.get_parameter('start_yaw').value)
        self._cos_y = math.cos(self.start_yaw)
        self._sin_y = math.sin(self.start_yaw)
        self.map_frame = str(self.get_parameter('map_frame').value)
        self.world_frame = str(self.get_parameter('world_frame').value)
        self.active_start = (self.start_x, self.start_y)

        self.pois: Dict[str, Dict] = {}
        self.cells_xy: Dict[str, Tuple[float, float]] = {}
        self.adj: Dict[str, List[str]] = {}
        self._load_city()

        self.mode = 'normal'
        self.paused = False
        self.stops: Dict[str, Dict] = {}
        self.seq = 0
        self.order: List[str] = []
        self.next_id: Optional[str] = None
        self.path_cells: List[str] = []
        self.last_plan_cell: Optional[str] = None
        self._last_marker_key = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=False)
        self.gz_world_xy: Optional[Tuple[float, float]] = None
        self.pose_hold_until = 0.0
        self.odom_xy = (0.0, 0.0)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub_goal = self.create_publisher(PoseStamped, '/goal', latched)
        self.pub_path = self.create_publisher(Path, '/planned_path', latched)
        self.pub_markers = self.create_publisher(MarkerArray, '/goal_markers', latched)
        self.pub_state = self.create_publisher(String, '/trip_state', latched)
        self.create_subscription(String, '/control_cmd', self._on_cmd, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(TFMessage, '/world/dynamic_pose', self._on_dynamic_pose, 10)
        self.create_timer(0.10, self._on_timer)
        self._publish_all()

    def _load_city(self) -> None:
        try:
            path = os.path.join(get_package_share_directory('xe_tu_hanh'), 'maps', 'current_scenario_info.json')
            with open(path, 'r', encoding='utf-8') as f:
                info = json.load(f)
            self.cells_xy = {f"{c['r']},{c['c']}": (float(c['x']), float(c['y'])) for c in info['cells']}
            self.adj = {k: list(v) for k, v in info['adjacency'].items()}
            self.pois = {p['id']: p for p in info.get('pois', [])}
        except Exception as exc:
            self.get_logger().error(f'Cannot load city info: {exc}')

    def world_to_map(self, wx: float, wy: float) -> Tuple[float, float]:
        dx, dy = wx - self.start_x, wy - self.start_y
        return dx * self._cos_y + dy * self._sin_y, -dx * self._sin_y + dy * self._cos_y

    def map_to_world(self, mx: float, my: float) -> Tuple[float, float]:
        return self.start_x + mx * self._cos_y - my * self._sin_y, self.start_y + mx * self._sin_y + my * self._cos_y

    def _on_dynamic_pose(self, msg: TFMessage) -> None:
        if msg.transforms and time.monotonic() >= self.pose_hold_until:
            tr = msg.transforms[0].transform
            self.gz_world_xy = (float(tr.translation.x), float(tr.translation.y))

    def _on_odom(self, msg: Odometry) -> None:
        self.odom_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def _robot_xy(self) -> Tuple[float, float]:
        if self.gz_world_xy is not None:
            return self.gz_world_xy
        try:
            t = self.tf_buffer.lookup_transform(self.world_frame, 'base_link', rclpy.time.Time())
            return float(t.transform.translation.x), float(t.transform.translation.y)
        except Exception:
            return self.map_to_world(*self.odom_xy)

    def _on_cmd(self, msg: String) -> None:
        try:
            p = json.loads(msg.data)
        except Exception:
            p = {'action': msg.data.strip()}
        act = str(p.get('action', '')).lower()
        sid = p.get('id')
        if act == 'pause':
            self.paused = True
        elif act == 'resume':
            self.paused = False
        elif act == 'toggle_pause':
            self.paused = not self.paused
        elif act == 'toggle_stop' and sid in self.pois:
            if sid in self.stops:
                del self.stops[sid]
            else:
                self.seq += 1
                self.stops[sid] = {'sel_seq': self.seq, 'level': 0, 'bump_seq': 0}
        elif act == 'set_mode' and p.get('mode') in MODES:
            self.mode = p['mode']
        elif act == 'bump' and sid in self.stops:
            lvl = max(0, min(MAX_LEVEL, self.stops[sid]['level'] + int(p.get('delta', 0))))
            if lvl != self.stops[sid]['level']:
                self.seq += 1
                self.stops[sid].update(level=lvl, bump_seq=self.seq)
        elif act == 'clear':
            self.stops.clear()
        elif act in ('reset', 'set_start'):
            self.active_start = (float(p.get('x', self.start_x)), float(p.get('y', self.start_y)))
            self.gz_world_xy = self.active_start
            self.pose_hold_until = time.monotonic() + 0.35
        elif act != 'replan':
            return
        self._publish_all()

    def _publish_all(self) -> None:
        rx, ry = self._robot_xy()
        start = nearest_cell(self.cells_xy, rx, ry)
        self.last_plan_cell = start
        stop_list = [{'id': i, 'cat': self.pois[i]['category'], 'cell': self.pois[i]['cell'], **s}
                     for i, s in self.stops.items()]
        plan = plan_trip(self.adj, start, stop_list, self.mode) if start else None
        if plan is None:
            plan = {'order': [], 'next': None, 'path': []}
        self.order, self.next_id, self.path_cells = plan['order'], plan['next'], plan['path']
        self._publish_outputs(rx, ry)

    def _publish_outputs(self, rx: float, ry: float) -> None:
        stamp = self.get_clock().now().to_msg()
        g = PoseStamped()
        g.header.stamp, g.header.frame_id = stamp, self.map_frame
        if self.next_id and not self.paused:
            poi = self.pois[self.next_id]
            g.pose.position.x, g.pose.position.y = self.world_to_map(poi['x'], poi['y'])
            g.pose.position.z = 0.0
        else:
            g.pose.position.x, g.pose.position.y = self.world_to_map(rx, ry)
            g.pose.position.z = -1.0
        g.pose.orientation.w = 1.0
        self.pub_goal.publish(g)

        path = Path()
        path.header.stamp, path.header.frame_id = stamp, self.map_frame
        pts = [(rx, ry)] + [self.cells_xy[k] for k in self.path_cells[1:]] if len(self.path_cells) >= 2 else []
        for wx, wy in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y = self.world_to_map(wx, wy)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)

        table = {i: {'level': s['level'], 'sel_seq': s['sel_seq']} for i, s in self.stops.items()}
        self.pub_state.publish(String(data=json.dumps({
            'mode': self.mode, 'paused': self.paused, 'order': self.order, 'next': self.next_id,
            'stops': table, 'path': [list(p) for p in pts],
        }, separators=(',', ':'))))

        mkey = (self.active_start, tuple(self.order))
        if mkey != self._last_marker_key and self.pub_markers.get_subscription_count() > 0:
            self._last_marker_key = mkey
            self._publish_markers(stamp)

    def _publish_markers(self, now) -> None:
        arr = MarkerArray()

        def mk(mid: int, mtype: int, wx: float, wy: float, z: float,
               scale: Tuple[float, float, float], rgb: Tuple[float, float, float], text: str = '') -> Marker:
            m = Marker()
            m.header.stamp, m.header.frame_id = now, self.map_frame
            m.ns, m.id, m.type, m.action = 'trip', mid, mtype, Marker.ADD
            m.pose.position.x, m.pose.position.y = self.world_to_map(wx, wy)
            m.pose.position.z, m.pose.orientation.w = z, 1.0
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b, m.color.a = (*rgb, 0.9)
            m.text = text
            return m

        arr.markers.append(mk(0, Marker.CYLINDER, *self.active_start, 0.15, (0.28, 0.28, 0.3), (0.1, 0.9, 0.2)))
        for n, pid in enumerate(self.order, start=1):
            p = self.pois[pid]
            arr.markers.append(mk(10 + n, Marker.CYLINDER, p['x'], p['y'], 0.2, (0.6, 0.6, 0.4), CAT_RGB[p['category']]))
            arr.markers.append(mk(100 + n, Marker.TEXT_VIEW_FACING, p['x'], p['y'], 0.9, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), str(n)))
        self.pub_markers.publish(arr)

    def _on_timer(self) -> None:
        if not self.stops or self.paused:
            return
        rx, ry = self._robot_xy()
        done = []
        for sid in list(self.stops.keys()):
            if self.mode == 'emergency' and sid != self.next_id:
                continue
            p = self.pois[sid]
            dx, dy = rx - p['x'], ry - p['y']
            if dx * dx + dy * dy <= ARRIVE_TOL_SQ:
                done.append(sid)
        if done:
            for sid in done:
                del self.stops[sid]
            self._publish_all()
            return
        cur_cell = nearest_cell(self.cells_xy, rx, ry)
        if cur_cell and cur_cell != self.last_plan_cell:
            self.last_plan_cell = cur_cell
            if cur_cell in self.path_cells:
                self.path_cells = self.path_cells[self.path_cells.index(cur_cell):]
                self._publish_outputs(rx, ry)
            else:
                self._publish_all()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = GoalManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
