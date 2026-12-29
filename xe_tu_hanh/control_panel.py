#!/usr/bin/env python3
"""City control panel (Tkinter) with 30 FPS in-place canvas updates & demo presets."""

import json
import math
import os
import time
import tkinter as tk
from typing import Dict, List, Optional, Tuple

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from xe_tu_hanh.world_geometry import load_city_info, parse_sdf_primitives, quat_to_yaw, yaw_to_quat

try:
    from gz.msgs.boolean_pb2 import Boolean
    from gz.msgs.pose_v_pb2 import Pose_V
    import gz.transport
    HAS_GZ_TRANSPORT = True
except Exception:
    HAS_GZ_TRANSPORT = False

CAT_COLOR = {'hospital': '#ef4444', 'school': '#facc15', 'work': '#3b82f6', 'home': '#22c55e'}
CAT_ICON = {'hospital': '+', 'school': 'T', 'work': 'W', 'home': 'H'}
MODE_LABEL = {'normal': 'Thường', 'priority': 'Ưu tiên', 'emergency': 'Khẩn cấp'}
CNN_LABEL = {'none': 'Trống', 'box': 'Hộp', 'cylinder': 'Trụ', 'person': 'Người', 'vehicle': 'Xe'}
BG, CARD, FG, MUTED = '#0f172a', '#1e293b', '#f8fafc', '#94a3b8'


class PanelNode(Node):
    """ROS side: robot pose, trip state, CNN class, commands."""

    def __init__(self) -> None:
        super().__init__('control_panel')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.pub_ctrl = self.create_publisher(String, '/control_cmd', 10)
        self.pub_cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(String, '/trip_state', self._on_trip, latched)
        self.create_subscription(String, '/avoid_state', self._on_state, 10)
        self.create_subscription(String, '/obstacle_class', self._on_cnn, 10)
        self.create_subscription(TFMessage, '/world/dynamic_pose', self._on_dynamic_pose, 10)
        self.gz_node = gz.transport.Node() if HAS_GZ_TRANSPORT else None

        self.trip: Dict = {'mode': 'normal', 'order': [], 'next': None, 'stops': {}, 'path': []}
        self.trip_ver = 0
        self.avoid_state, self.cnn_text = '-', 'Trống'
        self.paused = False
        self.pois: List[Dict] = []
        self.pois_by_id: Dict[str, Dict] = {}
        self.obstacles: List[Dict] = []
        self.start_pose = (0.0, 0.0, 0.0)
        self.prims: List[Dict] = []
        self.pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.gz_pose: Optional[Tuple[float, float, float]] = None
        self.hold_until = 0.0
        self.trail: List[Tuple[float, float]] = []
        self._load_city()

    def _load_city(self) -> None:
        try:
            info = load_city_info()
            self.pois = info.get('pois', [])
            self.pois_by_id = {p['id']: p for p in self.pois}
            self.obstacles = info.get('obstacles', [])
            sp = info['start_pose']
            self.start_pose = (float(sp['x']), float(sp['y']), float(sp['yaw']))
            self.pose = self.start_pose
            share = get_package_share_directory('xe_tu_hanh')
            with open(os.path.join(share, 'worlds', 'room.sdf'), 'r', encoding='utf-8') as f:
                self.prims = [
                    p for p in parse_sdf_primitives(f.read())
                    if p['kind'] == 'box' and p['name'] == 'city_buildings'
                ]
        except Exception as exc:
            self.get_logger().error(f'City load error: {exc}')

    def _on_trip(self, msg: String) -> None:
        try:
            self.trip = json.loads(msg.data)
            self.trip_ver += 1
            if 'paused' in self.trip:
                self.paused = bool(self.trip['paused'])
        except Exception:
            pass

    def _on_state(self, msg: String) -> None:
        self.avoid_state = msg.data.strip()

    def _on_cnn(self, msg: String) -> None:
        if ':' not in msg.data:
            return
        lbl, conf_s = msg.data.strip().split(':', 1)
        lbl = lbl.strip().lower()
        name = CNN_LABEL.get(lbl, lbl)
        try:
            conf = int(round(float(conf_s) * 100))
            self.cnn_text = name if lbl == 'none' else f'{name} ({conf}%)'
        except ValueError:
            self.cnn_text = name

    def _on_dynamic_pose(self, msg: TFMessage) -> None:
        if msg.transforms and time.monotonic() >= self.hold_until:
            tr = msg.transforms[0].transform
            q = tr.rotation
            self.gz_pose = (float(tr.translation.x), float(tr.translation.y),
                            quat_to_yaw(float(q.x), float(q.y), float(q.z), float(q.w)))

    def update_pose(self) -> None:
        if self.gz_pose is not None and time.monotonic() >= self.hold_until:
            self.pose = self.gz_pose
        x, y, _ = self.pose
        if not self.trail or (x - self.trail[-1][0]) ** 2 + (y - self.trail[-1][1]) ** 2 > 0.01:
            self.trail.append((x, y))
            if len(self.trail) > 600:
                self.trail = self.trail[-600:]

    def cmd(self, action: str, **kw) -> None:
        self.pub_ctrl.publish(String(data=json.dumps({'action': action, **kw}, separators=(',', ':'))))

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.cmd('pause' if paused else 'resume')
        if paused:
            self.pub_cmd_vel.publish(Twist())

    def reset_robot(self) -> None:
        x, y, yaw = self.start_pose
        self.pub_cmd_vel.publish(Twist())
        self.hold_until = time.monotonic() + 0.4
        if self.gz_node is not None:
            try:
                req = Pose_V()
                p = req.pose.add()
                p.name = 'xe_tu_hanh'
                p.position.x, p.position.y, p.position.z = x, y, 0.033
                p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = yaw_to_quat(yaw)
                self.gz_node.request('/world/room_world/set_pose_vector', req, Pose_V, Boolean, 1000)
            except Exception:
                pass
        self.pose = self.gz_pose = self.start_pose
        self.trail = [(x, y)]
        self.cmd('set_start', x=x, y=y, yaw=yaw)
        if self.paused:
            self.cmd('pause')


class PanelGUI:
    def __init__(self, node: PanelNode) -> None:
        self.node = node
        self.root = tk.Tk()
        self.root.title('Xe tự hành — Thành phố')
        self.root.configure(bg=BG)
        self.root.geometry('1180x760')
        self.scale = self.ox = self.oy = 0.0
        self.drag: Optional[Tuple[int, int]] = None
        self.rows_key = ''
        self._last_view = self._last_dyn = self._last_paused = None
        self._last_trip_ver = -1
        self._last_info = ''
        self._dyn_ids: Optional[Tuple[int, int, int]] = None

        self.mode_var = tk.StringVar(value='normal')
        self.speed_var = tk.StringVar(value='1.0')
        self.status = tk.StringVar(value='Click vào bệnh viện / trường / chỗ làm / nhà để chọn điểm đến.')

        right = tk.Frame(self.root, bg=BG, width=360)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)
        right.pack_propagate(False)
        self.canvas = tk.Canvas(self.root, bg='#090f1d', highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        tk.Label(self.root, textvariable=self.status, bg='#020617', fg=MUTED, anchor='w').pack(side=tk.BOTTOM, fill=tk.X)

        card = tk.Frame(right, bg=CARD, padx=8, pady=6)
        card.pack(fill=tk.X)
        tk.Label(card, text='CHẾ ĐỘ LỘ TRÌNH', bg=CARD, fg='#38bdf8', font=('Segoe UI', 9, 'bold')).pack(anchor='w')
        mode_row = tk.Frame(card, bg=CARD)
        mode_row.pack(fill=tk.X, pady=(2, 6))
        for key, txt in MODE_LABEL.items():
            tk.Radiobutton(mode_row, text=txt, value=key, variable=self.mode_var, indicatoron=False,
                           command=self._on_mode, bg='#334155', fg=FG, selectcolor='#0284c7',
                           activebackground='#475569', relief=tk.FLAT, padx=8, pady=4).pack(
                side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        tk.Label(card, text='TỐC ĐỘ XE', bg=CARD, fg='#38bdf8', font=('Segoe UI', 9, 'bold')).pack(anchor='w')
        spd_row = tk.Frame(card, bg=CARD)
        spd_row.pack(fill=tk.X, pady=(2, 6))
        for val, txt in (('0.7', 'Vừa (0.7x)'), ('1.0', 'Nhanh (1x)'), ('1.4', 'Rất nhanh (1.4x)')):
            tk.Radiobutton(spd_row, text=txt, value=val, variable=self.speed_var, indicatoron=False,
                           command=self._on_speed, bg='#334155', fg=FG, selectcolor='#059669',
                           activebackground='#475569', relief=tk.FLAT, padx=6, pady=3).pack(
                side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        preset_row = tk.Frame(card, bg=CARD)
        preset_row.pack(fill=tk.X)
        self._btn(preset_row, 'Demo 4 điểm', '#0369a1',
                  lambda: self._preset(['cl3', 'bv1', 'th2', 'nd6'], 'priority', 'Đã bật kịch bản Demo 4 điểm (Ưu tiên).'))
        self._btn(preset_row, 'Khẩn cấp BV', '#b91c1c',
                  lambda: self._preset(['cl1', 'nd1', 'bv2'], 'emergency', 'Đã bật kịch bản Khẩn cấp BV.'))
        self._btn(preset_row, 'Vừa bản đồ', '#334155', self._refit)

        self.lbl_info = tk.Label(right, text='', bg=BG, fg=FG, anchor='w', justify=tk.LEFT)
        self.lbl_info.pack(fill=tk.X, pady=4)
        self.list_frame = tk.Frame(right, bg=CARD, padx=6, pady=6)
        self.list_frame.pack(fill=tk.BOTH, expand=True)
        btns = tk.Frame(right, bg=BG)
        btns.pack(fill=tk.X, pady=(6, 0))
        self.btn_pause = self._btn(btns, 'Tạm dừng', '#d97706', self._on_pause)
        self._btn(btns, 'Xoá hết', '#475569', lambda: self.node.cmd('clear'))
        self._btn(btns, 'Reset xe', '#e11d48', self._on_reset)

        c = self.canvas
        c.bind('<Button-1>', self._on_click)
        c.bind('<MouseWheel>', lambda e: self._zoom(1.15 if e.delta > 0 else 1 / 1.15, e.x, e.y))
        c.bind('<Button-4>', lambda e: self._zoom(1.15, e.x, e.y))
        c.bind('<Button-5>', lambda e: self._zoom(1 / 1.15, e.x, e.y))
        for b in ('<ButtonPress-2>', '<ButtonPress-3>'):
            c.bind(b, lambda e: setattr(self, 'drag', (e.x, e.y)))
        for b in ('<B2-Motion>', '<B3-Motion>'):
            c.bind(b, self._on_drag)
        self.root.after(33, self._tick)

    @staticmethod
    def _btn(parent: tk.Widget, text: str, bg: str, cmd) -> tk.Button:
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg='#fff', relief=tk.FLAT, pady=4,
                      font=('Segoe UI', 9, 'bold'))
        b.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        return b

    def _preset(self, ids: List[str], mode: str, msg: str) -> None:
        self.node.cmd('set_stops', ids=ids, mode=mode)
        self.status.set(msg)

    def _refit(self) -> None:
        self._fit(self.canvas.winfo_width(), self.canvas.winfo_height())
        self._last_view = None

    def _fit(self, w: int, h: int) -> None:
        if self.node.prims:
            xs = [p['x'] - p['sx'] / 2 for p in self.node.prims] + [p['x'] + p['sx'] / 2 for p in self.node.prims]
            ys = [p['y'] - p['sy'] / 2 for p in self.node.prims] + [p['y'] + p['sy'] / 2 for p in self.node.prims]
        else:
            xs = [p['x'] for p in self.node.pois] or [-15.0, 15.0]
            ys = [p['y'] for p in self.node.pois] or [-15.0, 15.0]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) + 2.8
        self.scale = min(max(200, w), max(200, h)) / span
        self.ox, self.oy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

    def _w2c(self, x: float, y: float, hw: float, hh: float) -> Tuple[float, float]:
        return hw + (x - self.ox) * self.scale, hh - (y - self.oy) * self.scale

    def _c2w(self, cx: float, cy: float) -> Tuple[float, float]:
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        return self.ox + (cx - w / 2) / self.scale, self.oy - (cy - h / 2) / self.scale

    def _zoom(self, f: float, cx: float, cy: float) -> None:
        if self.scale <= 0.0:
            return
        wx, wy = self._c2w(cx, cy)
        self.scale = max(5.0, min(200.0, self.scale * f))
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.ox, self.oy = wx - (cx - w / 2) / self.scale, wy + (cy - h / 2) / self.scale

    def _on_drag(self, e) -> None:
        if self.drag and self.scale > 0.0:
            self.ox -= (e.x - self.drag[0]) / self.scale
            self.oy += (e.y - self.drag[1]) / self.scale
            self.drag = (e.x, e.y)

    def _on_click(self, e) -> None:
        if self.scale <= 0.0:
            return
        wx, wy = self._c2w(e.x, e.y)
        best = min(self.node.pois, key=lambda p: (p['x'] - wx) ** 2 + (p['y'] - wy) ** 2, default=None)
        if best and (best['x'] - wx) ** 2 + (best['y'] - wy) ** 2 <= 1.0:
            self.node.cmd('toggle_stop', id=best['id'])
            on = best['id'] not in self.node.trip['stops']
            self.status.set(f"{'Chọn' if on else 'Bỏ chọn'} {best['name']} — đã tính lại lộ trình")

    def _on_mode(self) -> None:
        self.node.cmd('set_mode', mode=self.mode_var.get())
        self.status.set(f'Chế độ: {MODE_LABEL[self.mode_var.get()]}')

    def _on_speed(self) -> None:
        sc = float(self.speed_var.get())
        self.node.cmd('set_speed', scale=sc)
        self.status.set(f'Tốc độ xe: {sc:.1f}x')

    def _on_pause(self) -> None:
        self.node.set_paused(not self.node.paused)
        self._sync_pause_btn()
        self.status.set('Đã tạm dừng xe.' if self.node.paused else 'Xe tiếp tục di chuyển.')

    def _sync_pause_btn(self) -> None:
        if self.node.paused == self._last_paused:
            return
        self._last_paused = self.node.paused
        self.btn_pause.configure(text='Tiếp tục' if self.node.paused else 'Tạm dừng',
                                 bg='#16a34a' if self.node.paused else '#d97706')

    def _on_reset(self) -> None:
        self.node.reset_robot()
        self._sync_pause_btn()
        self._last_dyn = None
        self.status.set('Đã đưa xe về điểm xuất phát.')

    def _draw_static(self, hw: float, hh: float) -> None:
        c, n = self.canvas, self.node
        c.delete('static')
        for p in n.prims:
            hx, hy, cs, sn = p['sx'] / 2, p['sy'] / 2, math.cos(p['yaw']), math.sin(p['yaw'])
            pts = [v for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                   for v in self._w2c(p['x'] + lx * cs - ly * sn, p['y'] + lx * sn + ly * cs, hw, hh)]
            wall = p.get('link', '').startswith('wall') or p['sx'] < 0.5 or p['sy'] < 0.5
            c.create_polygon(*pts, fill='#334155' if wall else '#475569', outline='#64748b', tags='static')
        for ob in n.obstacles:
            ox, oy = self._w2c(ob['x'], ob['y'], hw, hh)
            if ob['kind'] == 'person':
                ro = max(4.5, 0.20 * self.scale)
                c.create_oval(ox - ro, oy - ro, ox + ro, oy + ro, fill='#f59e0b', outline='#fef3c7', width=1.5, tags='static')
                c.create_text(ox, oy - ro - 6, text='Người', fill='#fcd34d', font=('Segoe UI', 7), tags='static')
            else:
                rx_o, ry_o = max(5.5, 0.28 * self.scale), max(4.0, 0.18 * self.scale)
                c.create_rectangle(ox - rx_o, oy - ry_o, ox + rx_o, oy + ry_o,
                                   fill='#a855f7', outline='#f3e8ff', width=1.5, tags='static')
                c.create_text(ox, oy - ry_o - 6, text='Xe', fill='#e9d5ff', font=('Segoe UI', 7), tags='static')

    def _draw_trip(self, hw: float, hh: float) -> None:
        c, n = self.canvas, self.node
        c.delete('trip')
        path = n.trip.get('path', [])
        if len(path) >= 2:
            flat = [v for pt in path for v in self._w2c(pt[0], pt[1], hw, hh)]
            c.create_line(*flat, fill='#064e3b', width=8, capstyle=tk.ROUND, joinstyle=tk.ROUND, tags='trip')
            c.create_line(*flat, fill='#10b981', width=3, capstyle=tk.ROUND, joinstyle=tk.ROUND, tags='trip')
            for k in range(0, len(path) - 1, 2):
                x0, y0 = self._w2c(path[k][0], path[k][1], hw, hh)
                x1, y1 = self._w2c(path[k + 1][0], path[k + 1][1], hw, hh)
                c.create_line(x0, y0, (x0 + x1) / 2, (y0 + y1) / 2, fill='#a7f3d0', width=2, arrow=tk.LAST, tags='trip')
        stops, order = n.trip.get('stops', {}), n.trip.get('order', [])
        order_idx = {pid: i + 1 for i, pid in enumerate(order)}
        r = max(8.0, 0.45 * self.scale)
        font_icon = ('Segoe UI', int(r * 0.9), 'bold')
        for p in n.pois:
            x, y = self._w2c(p['x'], p['y'], hw, hh)
            pid = p['id']
            sel, col = pid in stops, CAT_COLOR[p['category']]
            c.create_oval(x - r, y - r, x + r, y + r, fill=col if sel else '#0f172a',
                          outline=col, width=3 if sel else 2, tags='trip')
            c.create_text(x, y, text=str(order_idx[pid]) if (sel and pid in order_idx) else CAT_ICON[p['category']],
                          fill='#0f172a' if sel else col, font=font_icon, tags='trip')
            lvl = stops.get(pid, {}).get('level', 0)
            c.create_text(x, y + r + 8, text=p['name'] + (f'  [Ưu tiên {lvl}]' if sel and lvl else ''),
                          fill='#e2e8f0' if sel else '#64748b', font=('Segoe UI', 8), tags='trip')

    def _draw_dynamic(self, hw: float, hh: float) -> None:
        c, n = self.canvas, self.node
        rx, ry, ryaw = n.pose
        px, py = self._w2c(rx, ry, hw, hh)
        tx, ty = self._w2c(rx + 0.6 * math.cos(ryaw), ry + 0.6 * math.sin(ryaw), hw, hh)
        trail_pts = ([v for pt in n.trail for v in self._w2c(pt[0], pt[1], hw, hh)]
                     if len(n.trail) >= 2 else [px, py, px, py])
        if self._dyn_ids is None:
            lid = c.create_line(*trail_pts, fill='#38bdf8', width=2, tags='dyn')
            oid = c.create_oval(px - 7, py - 7, px + 7, py + 7, fill='#0284c7', outline='#e0f2fe', width=2, tags='dyn')
            aid = c.create_line(px, py, tx, ty, fill='#e0f2fe', width=3, arrow=tk.LAST, tags='dyn')
            self._dyn_ids = (lid, oid, aid)
        else:
            lid, oid, aid = self._dyn_ids
            c.coords(lid, *trail_pts)
            c.coords(oid, px - 7, py - 7, px + 7, py + 7)
            c.coords(aid, px, py, tx, ty)

    def _refresh_rows(self) -> None:
        trip = self.node.trip
        key = json.dumps([trip.get('order'), trip.get('stops'), trip.get('mode')], separators=(',', ':'))
        if key == self.rows_key:
            return
        self.rows_key = key
        self.mode_var.set(trip.get('mode', 'normal'))
        for w in self.list_frame.winfo_children():
            w.destroy()
        order = trip.get('order', [])
        if not order:
            tk.Label(self.list_frame, text='Chưa chọn điểm nào', bg=CARD, fg=MUTED).pack(anchor='w')
        for i, sid in enumerate(order, start=1):
            p, st = self.node.pois_by_id[sid], trip['stops'].get(sid, {'level': 0})
            row = tk.Frame(self.list_frame, bg=CARD)
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=f"{i}. {p['name']}", bg=CARD, fg=CAT_COLOR[p['category']], width=16,
                     anchor='w', font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)
            tk.Label(row, text=f"Mức {st['level']}", bg=CARD, fg=FG, width=6).pack(side=tk.LEFT)
            for txt, delta in (('▲', 1), ('▼', -1)):
                tk.Button(row, text=txt, width=2, relief=tk.FLAT, bg='#334155', fg=FG,
                          command=lambda s=sid, d=delta: self.node.cmd('bump', id=s, delta=d)).pack(side=tk.LEFT, padx=1)
            tk.Button(row, text='✕', width=2, relief=tk.FLAT, bg='#7f1d1d', fg=FG,
                      command=lambda s=sid: self.node.cmd('toggle_stop', id=s)).pack(side=tk.LEFT, padx=(4, 0))

    def _tick(self) -> None:
        if not rclpy.ok():
            return
        for _ in range(6):
            rclpy.spin_once(self.node, timeout_sec=0.0)
        self.node.update_pose()
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.scale <= 0.0 and cw > 50:
            self._fit(cw, ch)
        if self.scale > 0.0:
            hw, hh = cw * 0.5, ch * 0.5
            view = (round(self.scale, 3), round(self.ox, 4), round(self.oy, 4), cw, ch)
            view_changed = view != self._last_view
            if view_changed:
                self._last_view = view
                self._draw_static(hw, hh)
            trip_changed = view_changed or self.node.trip_ver != self._last_trip_ver
            if trip_changed:
                self._last_trip_ver = self.node.trip_ver
                self._draw_trip(hw, hh)
            rx, ry, ryaw = self.node.pose
            dyn_key = (round(rx, 2), round(ry, 2), round(ryaw, 2), len(self.node.trail))
            if view_changed or dyn_key != self._last_dyn:
                self._last_dyn = dyn_key
                self._draw_dynamic(hw, hh)
            if trip_changed:
                self.canvas.tag_raise('trip')
                self.canvas.tag_raise('dyn')
        self._refresh_rows()
        self._sync_pause_btn()

        t = self.node.trip
        nxt_id = t.get('next')
        nxt = self.node.pois_by_id[nxt_id]['name'] if nxt_id in self.node.pois_by_id else '-'
        path = t.get('path', [])
        rem_m = sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                    for i in range(len(path) - 1)) if len(path) >= 2 else 0.0
        info_txt = (f"Chế độ: {MODE_LABEL.get(t.get('mode'), '?')}  |  Còn: {len(t.get('order', []))} điểm ({rem_m:.1f}m)\n"
                    f"Kế tiếp: {nxt}  |  CNN: {self.node.cnn_text}\nTrạng thái: {self.node.avoid_state}")
        if info_txt != self._last_info:
            self._last_info = info_txt
            self.lbl_info.configure(text=info_txt)
        self.root.after(33, self._tick)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = PanelNode()
    try:
        PanelGUI(node).root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
