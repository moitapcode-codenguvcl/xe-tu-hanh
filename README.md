# Đồ Án Xe Tự Hành 4 Bánh (`xe_tu_hanh`) — ROS 2 Lyrical & Gazebo Sim 10.5.0

Gói mô phỏng và điều khiển xe tự hành 4 bánh vi sai trên nền **ROS 2 Lyrical** và **Gazebo Sim 10.5.0 (Jetty)** chạy trên WSL2 Ubuntu 26.04. Hệ thống tích hợp:
- **Node A (`avoid_obstacle`)**: Máy trạng thái né vật cản chủ động (FORWARD / TURN / RECOVER) kết hợp chống đi lòng vòng (`anti-looping`), dẫn đường BFS mê cung về đích (`/goal`) và watchdog an toàn khi mất `/scan`.
- **Node B (`classify_obstacle`)**: Mạng PyTorch CPU CNN 5 lớp (`none`, `box`, `cylinder`, `person`, `vehicle`) điều chỉnh khoảng cách giảm tốc và né theo ngữ nghĩa vật cản.
- **Node C (`slam_toolbox`)**: Dựng bản đồ 2D OccupancyGrid thời gian thực (`online_async`) và đóng vòng lặp (`loop closure`).
- **Node phụ trợ (`goal_manager` & `control_panel`)**: Tự động tính và vẽ đường đi ngắn nhất (`/planned_path`) từ điểm đầu tới đích trên cả mê cung (`maze`) và phòng (`room`), kèm **Bảng Điều Khiển GUI (`control_panel`)** cho phép click chuột chọn đích mới, tính lại đường đi (`Replan`), tạm dừng hoặc `Reset` xe ngay khi đang chạy.

---

## 1. Cài Đặt & Kích Hoạt Môi Trường (WSL2 Ubuntu 26.04)

```bash
# 1. Nạp môi trường ROS 2 Lyrical, workspace và Python venv (PyTorch CPU)
source /opt/ros/lyrical/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/venvs/xe/bin/activate

# 2. Biến môi trường tăng tốc GPU Mesa D3D12 trên WSLg (cho cảm biến gpu_lidar & camera)
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export QT_QPA_PLATFORM=xcb

# 3. Build gói xe_tu_hanh
cd ~/ros2_ws
colcon build --packages-select xe_tu_hanh
source install/setup.bash
```

---

## 2. Ánh Xạ Phần Cứng Thực Tế ↔ Mô Phỏng (Theo Yêu Cầu Đồ Án)

Theo nguyên tắc thiết kế mô phỏng tối giản (chỉ đưa các phần tử có tác động vật lý/thuật toán vào SDF, các linh kiện mạch điện chỉ mô tả trong báo cáo):

| Linh kiện xe thực tế | Vai trò trên xe thật | Tương đương trong mô phỏng (`xe_tu_hanh`) | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- |
| **Khung xe 4 bánh + 2 động cơ DC** | Truyền động vi sai 2 bánh sau, bánh đỡ tự lựa phía trước | `base_link`, `left_wheel`, `right_wheel`, `caster_wheel` trong [`model.sdf`](models/xe_tu_hanh/model.sdf) | Kích thước thân `0.30 × 0.20 × 0.08 m`, bán kính bánh `0.033 m`, khoảng cách 2 bánh `0.20 m`. |
| **Vi điều khiển Arduino Uno R3** | Đọc xung encoder, nhận lệnh vận tốc từ máy tính nhúng và băm xung PWM | Plugin `gz::sim::systems::DiffDrive` | Không mô phỏng vi điều khiển mức thanh ghi; `DiffDrive` trực tiếp nhận `/cmd_vel` và điều khiển khớp bánh xe. |
| **Mạch cầu H L293D** | Khuếch đại công suất điều khiển chiều quay và tốc độ động cơ DC | Giới hạn vận tốc & gia tốc trong `DiffDrive` + bộ lọc gia tốc ở `avoid_obstacle.py` | Tương đương giới hạn vật lý `\|v\| <= 0.40 m/s`, `\|ω\| <= 1.50 rad/s`, `a_max = 0.90 m/s²`. |
| **Pin NiMH 6V 3000mAh** | Cấp nguồn cho động cơ, mạch L293D và cảm biến | *Không đưa vào SDF* | Chỉ mô tả trong báo cáo phần cứng (không ảnh hưởng động học). |
| **Encoder quang học 2 kênh** | Đo tốc độ quay bánh xe để tính tích phân đường đi (Odometry) | Topic `/odom` và TF `odom -> base_link` phát từ `DiffDrive` (50 Hz) | Trong mô phỏng không có nhiễu trượt số đếm xung; trên xe thật cần kết hợp IMU/SLAM để khử trượt bánh. |
| **LiDAR 2D 360° (RPLIDAR C1)** | Quét khoảng cách 360° phát hiện vật cản và dựng bản đồ SLAM | Sensor `gpu_lidar` gắn tại `laser_frame` → topic `/scan` (10 Hz, 360 tia, `0.08–12.0 m`) | Đặt tại tâm ngang `base_link` (`z = +0.0585 m`). |
| **Camera RGB phía trước** | Thu ảnh phía trước để phân loại vật cản | Sensor `camera` tại `camera_link` → topic `/camera/image_raw` (`320×240`, `rgb8`, 15 Hz, FOV `60°`) | Đặt ở mũi xe `x = +0.15 m`. |
| **Cảm biến quán tính IMU (MPU6050)** | Đo vận tốc góc và gia tốc tuyến tính 3 trục | Sensor `imu` tại `imu_link` → topic `/imu` (100 Hz) | Dự phòng tích hợp bộ lọc EKF (`robot_localization`). |

---

## 3. Cấu Trúc Thư Mục & Kiến Trúc Node / Topic

```text
xe_tu_hanh/
├── config/
│   ├── avoid_params.yaml         # Tham số Node A cho phòng chuẩn (layout:=room)
│   ├── avoid_params_maze.yaml    # Tham số Node A cho mê cung (layout:=maze)
│   ├── bridge.yaml               # Cấu hình ros_gz_bridge (Gazebo <-> ROS 2)
│   ├── cnn_params.yaml           # Tham số Node B (ObstacleCNN) & tập dữ liệu
│   ├── rviz.rviz                 # Giao diện RViz2 (TF, LaserScan, Map, Camera, GoalMarkers)
│   ├── slam_params.yaml          # Tham số slam_toolbox cho phòng chuẩn
│   └── slam_params_maze.yaml     # Tham số slam_toolbox cho mê cung
├── launch/
│   └── sim.launch.py             # Launch file hợp nhất cho toàn bộ hệ thống
├── models/
│   ├── cnn/                      # Trọng số mạng obstacle_cnn.pt (~2.0 MB) & metadata JSON
│   └── xe_tu_hanh/               # Mô hình vật lý SDF của robot 4 bánh
├── scripts/                      # Script kiểm thử tự động & lưu bản đồ (save_map.sh, run_*_test.py)
├── worlds/
│   └── room.sdf                  # File SDF thế giới được sinh tự động theo seed / layout
└── xe_tu_hanh/
    ├── avoid_obstacle.py         # Node A: Bám đường ngắn nhất + né vật cản FSM + dừng tại đích
    ├── classify_obstacle.py      # Node B: Phân loại vật cản 5 lớp bằng PyTorch CPU CNN
    ├── control_panel.py          # Bảng điều khiển GUI 2D (chọn đích, Replan, Pause, Reset xe)
    ├── gen_world.py              # Bộ sinh thế giới SDF xác định theo seed
    ├── goal_manager.py           # Quản lý start/goal, tính đường ngắn nhất (/planned_path)
    ├── maze_world.py             # Bộ sinh mê cung DFS + vòng lặp + vật cản hành lang
    └── world_geometry.py         # Hàm hình học & quy hoạch đường đi (BFS, Dijkstra, SDF parser)
```

### Sơ đồ luồng dữ liệu ROS 2
```text
[Gazebo Sim 10.5]
   │ (gz.msgs)
   ▼
[ros_gz_bridge] ──► /scan (10 Hz) ──────────┬──► [Node A: avoid_obstacle] ──► /cmd_vel ──► [DiffDrive]
                ──► /odom (50 Hz) ──────────┼──► [Node C: slam_toolbox]   ──► /map & TF (map->odom)
                ──► /camera/image_raw ──────┼──► [Node B: classify_obstacle] ──► /obstacle_class ──► [Node A]
                ──► /imu (100 Hz)           │
[Bảng Điều Khiển / RViz2] ──► /goal_pose & /control_cmd ──► [goal_manager] ──► /goal & /planned_path ──► [Node A]
```

---

## 4. Hình Học Robot & Cảm Biến LiDAR (`model.sdf`)
- **Khoảng cách từ tâm LiDAR (`laser_frame`) tới mép ngoài của xe:**
  - Mép trước (`front_edge_offset`): `0.16 m`
  - Mép hông trái/phải (`side_edge_offset`): `0.12 m`
  - Mép đuôi xe (`rear_edge_offset`): `0.15 m`
- **Quy ước góc quét `/scan` (360 tia, ngược chiều kim đồng hồ — CCW):**
  - `angle = -π rad` (`-180°`, chỉ số `0`): phía sau (`-x`)
  - `angle = -π/2 rad` (`-90°`, chỉ số `90`): bên phải (`-y`)
  - `angle = 0.0 rad` (`0°`, chỉ số `180`): chính diện phía trước (`+x`)
  - `angle = +π/2 rad` (`+90°`, chỉ số `270`): bên trái (`+y`)

---

## 5. Hướng Dẫn Chạy Các Chế Độ

### 5.1. Chạy Node A (Né vật cản tự động trong phòng)
```bash
ros2 launch xe_tu_hanh sim.launch.py avoid:=true seed:=0
```
- **Lưu ý:** Không chạy `teleop_twist_keyboard` cùng lúc với `avoid:=true` để tránh xung đột lệnh trên `/cmd_vel`.
- **Cơ chế chống đi lòng vòng (`anti-looping / anti-circling`):**
  1. Tự động đảo hướng rẽ nếu xe rẽ lặp liên tiếp cùng một chiều (`same_turn_streak`) kể cả khi đi sát tường/trụ (miễn là hướng đối diện đủ khoảng trống an toàn `>= min_alt_turn_clearance`).
  2. Theo dõi quỹ đạo trong cửa sổ trượt `14.0 s` (`_is_looping_in_window`): nếu quãng đường đi được `>= 2.20 m` (hoặc góc quay tích lũy `> 360°`) nhưng độ dịch chuyển tịnh `< 0.55 m`, xe tự động kích hoạt rẽ thoát vòng lặp.
- **Watchdog mất `/scan`:** Nếu không nhận được `/scan` quá `0.50 s` (`scan_timeout`), Node A chuyển sang `SCAN_LOST_STOP` và phát `/cmd_vel = (0, 0)` liên tục cho tới khi `/scan` phục hồi.

### 5.2. Chạy kết hợp Node A + Node B (CNN 5 lớp) + Thế giới có Người & Xe (`special:=4`)
```bash
ros2 launch xe_tu_hanh sim.launch.py avoid:=true cnn:=true special:=4 seed:=0
```
- `/obstacle_class` (`std_msgs/msg/String`) phát ở tần số `3.0 Hz` theo định dạng `"label:confidence"` (`none`, `box`, `cylinder`, `person`, `vehicle`).
- Khi gặp `person`, xe giảm tốc từ `2.0 m`, rẽ sớm ở `0.85 m` và dừng hẳn chờ (`WAIT_PERSON`) nếu khoảng cách `< 0.55 m`.

### 5.3. Chạy kết hợp Node A + Node C (SLAM `slam_toolbox`) & Lưu Bản Đồ
```bash
ros2 launch xe_tu_hanh sim.launch.py slam:=true avoid:=true seed:=0
```
Lưu bản đồ OccupancyGrid (`.pgm` + `.yaml`) và PoseGraph:
```bash
~/ros2_ws/src/xe_tu_hanh/scripts/save_map.sh room_seed0
```

### 5.4. Chạy Thế Giới Mê Cung (`layout:=maze`), Chọn Start/Goal & Vật Cản Hành Lang
```bash
# Chạy mê cung 6x6 với điểm đầu (0,0), đích (5,5), 4 vật cản hành lang, đầy đủ SLAM + CNN + Avoid
ros2 launch xe_tu_hanh sim.launch.py \
  layout:=maze seed:=0 \
  start_cell:="0,0" goal_cell:="5,5" \
  obstacles:=4 obstacle_seed:=3 \
  avoid:=true cnn:=true slam:=true
```

### 5.5. Bảng Tham Số Launch (`launch/sim.launch.py`)

| Tham số | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `layout` | `room` | Kiểu bản đồ: `room` (phòng 8×8m có 4 trụ + 6 vật cản) hoặc `maze` (mê cung). |
| `seed` | `0` | Seed ngẫu nhiên xác định cho vị trí vật cản hoặc cấu trúc mê cung. |
| `special` | `0` | Số vật cản trong `room` được thay bằng mô hình `person`/`vehicle`. |
| `cell_size` | `1.4` | Bước ô mê cung (`m`). Bề rộng hành lang thông thủy = `1.4 - 0.15 = 1.25 m >= 1.20 m`. |
| `rows`, `cols` | `6`, `6` | Kích thước lưới mê cung (`6×6 = 36` ô). |
| `loops` | `4` | Số vách ngăn trong mê cung được mở thông để tạo vòng lặp cho SLAM loop closure. |
| `start_cell`, `goal_cell` | `""` | Ô xuất phát và ô đích `"r,c"` trong mê cung (mặc định `(0,0)` tới `(5,5)`). |
| `start`, `goal` | `""` | Tọa độ xuất phát `"x,y,yaw"` và đích `"x,y"` trong hệ tọa độ `world`. |
| `obstacles` | `0` | Số vật cản đặt dọc hành lang mê cung (chừa hành lang lách qua `>= 0.85 m`). |
| `obstacle_seed` | `0` | Seed ngẫu nhiên cho loại và vị trí vật cản trong mê cung. |
| `avoid`, `cnn`, `slam` | `false` | Bật/tắt Node A (`avoid_obstacle`), Node B (`classify_obstacle`), Node C (`slam_toolbox`). |
| `gui`, `rviz`, `panel` | `false`, `true`, `false` | Bật cửa sổ Gazebo GUI (`gui:=true`), RViz2 (`rviz:=true`), và Bảng điều khiển 2D (`panel:=true`). |
| `rtf` | `1.0` | Hệ số tốc độ mô phỏng `real_time_factor` của Gazebo. |

---

## 6. Bảng Điều Khiển Trực Quan (`control_panel`) & Kịch Bản Demo Khi Báo Cáo

### 6.1. Khởi chạy toàn hệ thống kèm Bảng Điều Khiển (1 lệnh duy nhất)
```bash
ros2 launch xe_tu_hanh sim.launch.py \
  layout:=maze seed:=0 \
  start_cell:="0,0" goal_cell:="5,5" \
  obstacles:=4 obstacle_seed:=3 \
  avoid:=true cnn:=true slam:=true panel:=true
```

### 6.2. Các thao tác trực tiếp trên Bảng Điều Khiển (`control_panel`)
1. **Chọn Điểm Đến (Goal) mới**:
   - **Click chuột trái** vào bất kỳ ô nào trên sơ đồ 2D (hoặc chọn ô `r,c` từ danh sách / nhập tọa độ `X, Y` rồi bấm **"🚀 Đi tới Đích đã chọn"**).
   - Hệ thống tự động vẽ lại đường ngắn nhất màu xanh lá (`/planned_path`) trên cả Bảng điều khiển lẫn RViz2 và xe lập tức di chuyển tới đích mới (kể cả khi đang dừng ở đích cũ `GOAL_REACHED`).
2. **Tính lại đường đi mới (`🔄 Tính lại đường đi mới - Replan`)**:
   - Tính lại đường ngắn nhất xuất phát từ vị trí hiện tại của xe tới đích và đặt lại bộ đếm hiệu suất quãng đường.
3. **Reset xe về Điểm Đầu (`⏮ Reset xe về Điểm Đầu` hoặc Click chuột phải lên bản đồ)**:
   - Dịch chuyển xe trong Gazebo về vị trí xuất phát ban đầu (hoặc tới ô vừa click chuột phải), xóa trạng thái cũ và tính lại đường đi mà **không cần tắt/mở lại `ros2 launch`**.
4. **Tạm dừng / Tiếp tục (`⏸ Tạm dừng xe`)** & **Lưu bản đồ SLAM (`💾 Lưu bản đồ SLAM`)**.

### 6.3. Kiểm thử tự động nhanh (< 30 giây)
```bash
# 1. Unit test thuật toán tìm đường ngắn nhất (Maze BFS + Room Dijkstra) — chạy ~0.6 giây
python3 -m pytest src/xe_tu_hanh/test/test_planner.py -q

# 2. Kiểm thử mô phỏng đi tới đích & đổi đích động giữa chừng — chạy ~25 giây
python3 src/xe_tu_hanh/scripts/run_goal_test.py \
  --seed 0 --start-cell 0,0 --goal-cell 2,1 --dynamic-goal-cell 1,2 --rtf 2.0
```

