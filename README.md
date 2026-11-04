# Package `xe_tu_hanh` (ROS 2 Lyrical + Gazebo Sim 10.5.0)

## 1. Robot & LiDAR Geometry (Measured & Verified in Step 2 - Part 0)
- **Chassis (`base_link`)**: Box `0.30 x 0.20 x 0.08 m`.
- **Drive Wheels (`left_wheel`, `right_wheel`)**: Cylinder radius `0.033 m`, width `0.026 m`, wheel separation `0.20 m` (outer wheel edges at `y = +/- 0.113 m`).
- **Front Camera (`camera_link`)**: Pose `x = +0.15 m`, box `0.02 x 0.04 x 0.02 m` (front tip reaches `x = +0.16 m`).
- **LiDAR (`laser_frame` - RPLIDAR C1)**:
  - Horizontal offset relative to `base_link` center: `lidar_offset_x = 0.0 m`, `lidar_offset_y = 0.0 m` (`z = +0.0585 m`).
  - Distance from LiDAR center to robot edges:
    - Front tip (`front_edge_offset`): `0.16 m`
    - Side outer edge (`side_edge_offset`): `0.12 m`
    - Rear edge (`rear_edge_offset`): `0.15 m`
  - `/scan` angle layout:
    - `angle_min = -3.141593 rad` (`-180 deg`, index `0`, pointing to the rear `-x`).
    - `angle = -1.570796 rad` (`-90 deg`, index `90`, pointing to the right `-y`).
    - `angle = 0.0 rad` (`0 deg`, index `180`, pointing straight ahead `+x`).
    - `angle = +1.570796 rad` (`+90 deg`, index `270`, pointing to the left `+y`).
    - `angle_increment = +0.017453 rad` (`+1.0 deg/ray`), increasing **counter-clockwise (CCW)** when viewed from above.
- **Hardware Omission Note**: Physical microcontroller (Arduino), motor driver (L293D), and battery pack are omitted from the Gazebo physics simulation; velocity commands `/cmd_vel` are handled directly by `gz::sim::systems::DiffDrive`.

## 2. Node A (`avoid_obstacle`) & `/obstacle_class` Specification
- **Launch Autonomous Obstacle Avoidance**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py avoid:=true
  ```
- **Important**: Do **NOT** run `teleop_twist_keyboard` at the same time as `avoid:=true`, as both publish to `/cmd_vel`.
- **`/scan` Loss Watchdog (Step 4 - Part 5)**:
  - If no new `/scan` message is received for `> scan_timeout` (`0.50 s`, configured in `config/avoid_params.yaml`), Node A enters `SCAN_LOST_STOP` mode, logs a warning, and continuously publishes `/cmd_vel = (0.0, 0.0)` until `/scan` recovers.
- **Unified CNN Topic Format (`/obstacle_class`, `std_msgs/msg/String`)**:
  - Format: `"label:confidence"` (e.g., `"person:0.93"`, `"box:0.85"`, `"none:1.0"`).
  - Valid labels: `none`, `box`, `cylinder`, `person`, `vehicle`.
  - If `confidence < 0.60`, Node A treats the obstacle as a generic static obstacle (`box`).
  - If no message is received within `1.0 s` (`class_timeout_sec`), Node A resets the active class to `none`.

## 3. Node C: SLAM (`slam_toolbox` Online Async) & Map Saving
- **Launch SLAM + Autonomous Exploration Together**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py slam:=true avoid:=true seed:=0
  ```
- **Save 2D OccupancyGrid (`.pgm` + `.yaml`) and Pose Graph (`.posegraph` + `.data`)**:
  ```bash
  ~/ros2_ws/src/xe_tu_hanh/scripts/save_map.sh room_seed0
  ```
- **Simulation vs. Real Robot Mapping & Limitations**:
  - **Odometry (Sim vs. Real)**: In simulation, `/odom` comes directly from `gz::sim::systems::DiffDrive` without artificial Gaussian noise, so wheel odometry is nearly ideal (aside from minor physical tire slip during hard turns). On the physical robot, odometry must be computed from wheel encoders (which suffer from wheel slip, unequal wheel radii, and floor unevenness) or rely heavily on `slam_toolbox` scan matching and IMU sensor fusion (EKF in Step 5).
  - **Current SLAM Limitations**:
    1. `slam_toolbox` assumes a static environment and does not actively filter out moving obstacles from the occupancy grid.
    2. Camera images (`/camera/image_raw`) are not fused into SLAM; mapping relies solely on 2D LiDAR (`/scan`) and odometry (`/odom`).

## 4. Node B: CNN Obstacle Classifier (`classify_obstacle`)
- **Launch Node B (`cnn:=true`) with Node A (`avoid:=true`) and Person/Vehicle World (`special:=4`)**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py avoid:=true cnn:=true special:=4 seed:=0
  ```
- **Topics & Parameters (`config/cnn_params.yaml`)**:
  - Subscribes: `/camera/image_raw` (`sensor_msgs/msg/Image`, `320x240`, `rgb8`, decoded directly via `numpy`).
  - Publishes:
    - `/obstacle_class` (`std_msgs/msg/String`) at `3.0 Hz` in `"label:confidence"` format (`none`, `box`, `cylinder`, `person`, `vehicle`).
    - `/camera/annotated` (`sensor_msgs/msg/Image`, `rgb8`) with an overlay banner showing predicted label, softmax confidence, and inference latency (`ms`).
- **Architectural Limitations of Node B + Node A Coupling**:
  1. **Whole-image classification without 2D/3D localization**: `ObstacleCNN` classifies the entire camera frame into a single class (`none`, `box`, `cylinder`, `person`, `vehicle`) rather than predicting bounding boxes or object coordinates.
  2. **Nearest-obstacle association assumption in Node A**: Node A (`avoid_obstacle`) assumes that the closest obstacle detected in the front LiDAR sector (`[-32 deg, +32 deg]`) is the exact same object seen by Node B in the camera's `60 deg` horizontal FOV. This assumption fails when two different obstacles sit side-by-side or at different depths within the front FOV (e.g., a low box closer to LiDAR in front of a person visible in the camera).

## 5. Step 5: Maze World (`layout:=maze`), Start/Goal Selection, `goal_manager`, & Corridor Obstacles

### 5.1 Unified Launch Command Examples
- **Default Room (unchanged behavior and SHA256 hashes from Steps 1–4)**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py
  ```
- **Maze World with Start/Goal Cells, Corridor Obstacles, SLAM, Node A, & Node B**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py \
    layout:=maze seed:=0 \
    start_cell:="0,0" goal_cell:="5,5" \
    obstacles:=4 obstacle_seed:=3 \
    avoid:=true cnn:=true slam:=true
  ```
- **Maze World with Explicit World Coordinates (`start:="x,y,yaw"`, `goal:="x,y"`)**:
  ```bash
  ros2 launch xe_tu_hanh sim.launch.py \
    layout:=maze seed:=7 \
    start:="-2.1,2.1,-0.7854" goal:="2.1,-2.1" \
    avoid:=true slam:=true
  ```

### 5.2 Launch Parameters Table (`launch/sim.launch.py`)

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `layout` | `room` | World layout: `room` (default, preserves Step 1–4 SHA256 hashes) or `maze`. |
| `seed` | `0` | Deterministic seed for room obstacle layout or maze spanning-tree + loop generation. |
| `cell_size` | `1.4` | Maze cell pitch (`m`). Clear corridor width is `cell_size - 0.15 = 1.25 m >= 1.20 m` (rejected if `< 1.20 m`). |
| `rows`, `cols` | `6`, `6` | Maze grid dimensions (`6x6 = 36` cells, `8.4 x 8.4 m` outer span). |
| `loops` | `4` | Number of internal walls removed from the spanning tree to create cycles for SLAM loop closure. |
| `start_cell` | `""` | Start cell `"r,c"` in `maze` (`r` grows `+y` north, `c` grows `+x` east; cell `0,0` is south-west). |
| `start_yaw` | `""` | Optional initial yaw (`rad`) when using `start_cell` (auto-aligns with open corridor toward goal if omitted). |
| `start` | `""` | Start pose `"x,y,yaw"` in **WORLD** coordinates (`0,0,0` default in `room`; cell `0,0` default in `maze`). |
| `goal_cell` | `""` | Goal cell `"r,c"` in `maze` (defaults to `"5,5"` in `maze` when `goal` is omitted). |
| `goal` | `""` | Goal coordinates `"x,y"` in **WORLD** frame. |
| `obstacles` | `0` | Number of corridor obstacles (`box`, `cylinder`, `person`, `vehicle`) placed inside `maze` corridors. |
| `obstacle_seed` | `0` | Independent random seed for corridor obstacle positions, classes, and scales. |
| `obstacle_types` | `box,cylinder,person,vehicle` | Comma-separated obstacle classes allowed when `obstacles > 0`. |
| `block_corridor` | `false` | Reserved for Step 6 dynamic replanning (default `false` ensures every corridor leaves `>= 0.85 m` passage). |
| `avoid` | `false` | Start Node A (`avoid_obstacle`; automatically loads `config/avoid_params_maze.yaml` when `layout:=maze`). |
| `cnn` | `false` | Start Node B (`classify_obstacle` PyTorch CNN at `3 Hz` with pre-decode frame throttling). |
| `slam` | `false` | Start Node C (`slam_toolbox` online async). |
| `gui`, `rviz` | `false`, `true` | Enable Gazebo GUI window (`gui:=true`) and RViz2 window (`rviz:=true`). |
| `rtf` | `1.0` | Target Gazebo `real_time_factor`. |
| `venv_site_packages` | `$XE_VENV_SITE_PACKAGES` | Path to Python virtualenv `site-packages` containing PyTorch for Node B. |

### 5.3 Coordinate Frame Relationship (`world <-> map`) & `goal_manager`
- **Verified `world <-> map` Relationship**:
  - In Gazebo (`gz-sim-diff-drive-system`), `/odom` is initialized at `(0, 0, 0)` at the robot's spawn pose `(start_x, start_y, start_yaw)` in the Gazebo `world` frame, and `slam_toolbox` initializes `map -> odom` as identity at startup.
  - Consequently, the `map` frame origin coincides with the robot's initial start pose `(start_x, start_y, start_yaw)` in the `world` frame:
    - `p_map = R(-start_yaw) * (p_world - p_start)`
    - `p_world = p_start + R(+start_yaw) * p_map`
  - `sim.launch.py` publishes the static transform `world -> map` (`translation = (start_x, start_y, 0)`, `yaw = start_yaw`) so the TF tree `world -> map -> odom -> base_link -> laser_frame` is always complete.
- **Selecting / Updating Goal in RViz2 ("2D Goal Pose")**:
  - `goal_manager` (`xe_tu_hanh/goal_manager.py`) converts the initial launch goal from `world` to `map` and publishes:
    - `/goal` (`geometry_msgs/msg/PoseStamped` in `map` frame, QoS `TRANSIENT_LOCAL` + `RELIABLE`).
    - `/goal_markers` (`visualization_msgs/msg/MarkerArray` in `map` frame: green cylinder/arrow at start, red cylinder/text at goal).
  - In the RViz2 toolbar, click **"2D Goal Pose"** (configured on topic `/goal_pose` in `config/rviz.rviz`), then click-and-drag on the map to set a new goal at runtime. `goal_manager` immediately updates `/goal` and moves the red goal marker in RViz2.

