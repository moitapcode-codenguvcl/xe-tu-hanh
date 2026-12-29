#!/usr/bin/env python3
"""Trip manager (`goal_manager`): multi-stop planning on the city cell graph."""

import json
import math
import time
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from xe_tu_hanh.route_planner import MAX_LEVEL, MODES, plan_trip
from xe_tu_hanh.world_geometry import load_city_info, nearest_cell

ARRIVE_TOL_SQ = 0.65 * 0.65


class GoalManagerNode(Node):
    """Plans the visiting order and feeds `/goal` one stop at a time."""

    def __init__(self) -> None:
        super().__init__('goal_manager')
        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)
        self.declare_parameter('world_frame', 'world')
        self.start_x = float(self.get_parameter('start_x').value)
        self.start_y = float(self.get_parameter('start_y').value)
        self.start_yaw = float(self.get_parameter('start_yaw').value)
        self._cos_y, self._sin_y = math.cos(self.start_yaw), math.sin(self.start_yaw)
        self.world_frame = str(self.get_parameter('world_frame').value)

        info = load_city_info()
        self.cells_xy: Dict[str, Tuple[float, float]] = {
            f"{c['r']},{c['c']}": (float(c['x']), float(c['y'])) for c in info.get('cells', [])
        }
        self.adj: Dict[str, List[str]] = {k: list(v) for k, v in info.get('adjacency', {}).items()}
        self.pois: Dict[str, Dict] = {p['id']: p for p in info.get('pois', [])}

        self.mode, self.paused = 'normal', False
        self.stops: Dict[str, Dict] = {}
        self.seq = 0
        self.order: List[str] = []
        self.next_id: Optional[str] = None
        self.path_cells: List[str] = []
        self.last_plan_cell: Optional[str] = None

        self.gz_world_xy: Optional[Tuple[float, float]] = None
        self.pose_hold_until = 0.0
        self.odom_xy = (0.0, 0.0)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub_goal = self.create_publisher(PoseStamped, '/goal', latched)
        self.pub_path = self.create_publisher(Path, '/planned_path', latched)
        self.pub_state = self.create_publisher(String, '/trip_state', latched)
        self.create_subscription(String, '/control_cmd', self._on_cmd, 10)
        self.create_subscription(Odometry, '/odom', self._on_odom, 10)
        self.create_subscription(TFMessage, '/world/dynamic_pose', self._on_dynamic_pose, 10)
        self.create_timer(0.10, self._on_timer)
        self._publish_all()

    def _on_dynamic_pose(self, msg: TFMessage) -> None:
        if msg.transforms and time.monotonic() >= self.pose_hold_until:
            tr = msg.transforms[0].transform
            self.gz_world_xy = (float(tr.translation.x), float(tr.translation.y))

    def _on_odom(self, msg: Odometry) -> None:
        self.odom_xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def _robot_xy(self) -> Tuple[float, float]:
        if self.gz_world_xy is not None:
            return self.gz_world_xy
        ox, oy = self.odom_xy
        return self.start_x + ox * self._cos_y - oy * self._sin_y, self.start_y + ox * self._sin_y + oy * self._cos_y

    def _on_cmd(self, msg: String) -> None:
        try:
            p = json.loads(msg.data)
        except Exception:
            p = {'action': msg.data.strip()}
        act, sid = str(p.get('action', '')).lower(), p.get('id')

        if act in ('pause', 'resume', 'toggle_pause'):
            self.paused = True if act == 'pause' else (False if act == 'resume' else not self.paused)
        elif act == 'toggle_stop' and sid in self.pois:
            if sid in self.stops:
                del self.stops[sid]
            else:
                self.seq += 1
                self.stops[sid] = {'sel_seq': self.seq, 'level': 0, 'bump_seq': 0}
        elif act == 'set_stops':
            self.stops.clear()
            levels = p.get('levels') or {}
            if p.get('mode') in MODES:
                self.mode = p['mode']
            for s in p.get('ids', []):
                if s in self.pois:
                    self.seq += 1
                    lvl = max(0, min(MAX_LEVEL, int(levels.get(s, 0))))
                    self.stops[s] = {'sel_seq': self.seq, 'level': lvl, 'bump_seq': self.seq if lvl > 0 else 0}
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
            self.gz_world_xy = (float(p.get('x', self.start_x)), float(p.get('y', self.start_y)))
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
        g.header.stamp, g.header.frame_id = stamp, self.world_frame
        if self.next_id and not self.paused:
            poi = self.pois[self.next_id]
            g.pose.position.x, g.pose.position.y, g.pose.position.z = poi['x'], poi['y'], 0.0
        else:
            g.pose.position.x, g.pose.position.y, g.pose.position.z = rx, ry, -1.0
        g.pose.orientation.w = 1.0
        self.pub_goal.publish(g)

        path = Path()
        path.header.stamp, path.header.frame_id = stamp, self.world_frame
        pts = [(rx, ry)] + [self.cells_xy[k] for k in self.path_cells[1:]] if len(self.path_cells) >= 2 else []
        for wx, wy in pts:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.orientation.w = wx, wy, 1.0
            path.poses.append(ps)
        self.pub_path.publish(path)

        table = {i: {'level': s['level'], 'sel_seq': s['sel_seq']} for i, s in self.stops.items()}
        self.pub_state.publish(String(data=json.dumps({
            'mode': self.mode, 'paused': self.paused, 'order': self.order, 'next': self.next_id,
            'stops': table, 'path': [list(p) for p in pts],
        }, separators=(',', ':'))))

    def _on_timer(self) -> None:
        if not self.stops or self.paused:
            return
        rx, ry = self._robot_xy()
        done = [
            sid for sid in list(self.stops.keys())
            if (self.mode != 'emergency' or sid == self.next_id)
            and (rx - self.pois[sid]['x']) ** 2 + (ry - self.pois[sid]['y']) ** 2 <= ARRIVE_TOL_SQ
        ]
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
