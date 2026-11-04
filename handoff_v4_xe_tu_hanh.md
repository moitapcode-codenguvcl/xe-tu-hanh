# HANDOFF v4 — ĐỒ ÁN XE TỰ HÀNH 4 BÁNH (`xe_tu_hanh`)
**Cập nhật:** 04/11/2026 | **Trạng thái:** Đã hoàn tất Rà soát, Dọn dẹp, Sửa lỗi đi lòng vòng & Kiểm thử tổng thể (Bước 1 → Bước 5).

---

## 1. Tóm Tắt Hiện Trạng Dự Án
- **Hệ điều hành & Nền tảng:** WSL2 Ubuntu 26.04, ROS 2 Lyrical, Gazebo Sim 10.5.0 (Jetty), `ros_gz_bridge`, `slam_toolbox`, PyTorch CPU (`~/venvs/xe`).
- **Kho mã nguồn:** `/home/doanhuynhanhvu/ros2_ws/src/xe_tu_hanh` (đã khởi tạo Git, dung lượng sau dọn dẹp giảm từ **87 MB** xuống **~16 MB**, thư mục `install/` giảm từ **~75 MB** xuống **2.7 MB**).
- **Bản sao lưu an toàn trước khi dọn:** `/home/doanhuynhanhvu/xe_tu_hanh_backup_pre_cleanup.tar.gz` (19 MB).

---

## 2. Nhật Ký Những Gì Đã Xóa / Sửa Trong Đợt Review & Lý Do

### 2.1. Các file và thư mục rác đã xóa
1. **`xe_tu_hanh/run_avoid_test.py` & `xe_tu_hanh/run_slam_test.py`**:
   - *Lý do:* Bản sao trùng lặp 100% (`diff -u` = 0 dòng) với 2 script cùng tên trong `scripts/` và không được khai báo trong `entry_points` của `setup.py`.
2. **`config/maze_params.yaml`**:
   - *Lý do:* File cấu hình chết (không được bất kỳ launch file hay script nào nạp; tên tham số bên trong lệch với `goal_manager.py`).
3. **`maps/my_map.*`, `maps/test_part3.*` và các file nhị phân `maps/*.posegraph`, `maps/*.data`**:
   - *Lý do:* Bản đồ thử nghiệm thủ công không dùng tới và các file nhị phân `.posegraph`/`.data` nặng ~69 MB. Toàn bộ bản đồ kết quả `.pgm`, `.yaml`, `.png` và `.json` vẫn được giữ nguyên (thư mục `maps/` giảm từ **71 MB** xuống **716 KB**).
4. **6 thư mục rỗng trong `dataset_holdout2024/{train,val,raw_samples}` và `dataset_test3033/{train,val,raw_samples}`**:
   - *Lý do:* Sinh thừa khi chạy `collect_dataset.py --test-only`. Đã sửa luôn `collect_dataset.py` để không tạo thư mục rỗng.
5. **Bytecode cache & file log tạm**:
   - Đã xóa `xe_tu_hanh/__pycache__/`, `scripts/__pycache__/`, `~/ros2_ws/log/*`, `~/xe_install.log`, `/tmp/launch_params_*`, `check1.sh`, `check2.sh` và thêm `.gitignore` chuẩn.

### 2.2. Tối ưu cấu hình gói (`setup.py`, `package.xml`, `config/bridge.yaml`)
1. **[`setup.py`](setup.py)**:
   - Bỏ copy `maps/*` và `scripts/*` trong `data_files`, giúp `colcon build` không copy 71 MB dữ liệu thừa sang `install/` mỗi lần build.
2. **[`package.xml`](package.xml)**:
   - Xóa 2 dependency khai báo thừa không dùng (`cv_bridge`, `lifecycle_msgs`).
   - Bổ sung đầy đủ các dependency thực tế đang sử dụng (`std_msgs`, `rosgraph_msgs`, `ament_index_python`, `python3-numpy`, `python3-pil`, `python3-yaml`).
3. **[`config/bridge.yaml`](config/bridge.yaml)**:
   - Gỡ bỏ `/camera/camera_info` (0 subscriber) để tiết kiệm băng thông bridge.
   - Giữ lại `/imu` để phục vụ phép thử Bước 1 và dự phòng cho EKF (`robot_localization`).

### 2.3. Dọn code chết, gộp code lặp & xóa đường dẫn cứng
1. **Gộp hàm tiện ích vào [`xe_tu_hanh/world_geometry.py`](xe_tu_hanh/world_geometry.py)**:
   - Đưa `normalize_angle`, `yaw_to_quat`, `quat_to_yaw` vào `world_geometry.py` và import dùng chung tại `avoid_obstacle.py`, `goal_manager.py`, `collect_dataset.py`, `run_cnn_test.py`.
2. **Gộp định nghĩa mạng [`ObstacleCNN`](xe_tu_hanh/classify_obstacle.py)**:
   - Sửa [`scripts/train_cnn.py`](scripts/train_cnn.py) để import trực tiếp `ObstacleCNN` từ `xe_tu_hanh.classify_obstacle` thay vì định nghĩa lặp lại 45 dòng code kiến trúc mạng.
3. **Dọn code chết trong `launch/sim.launch.py`, `gen_world.py`, `maze_world.py`, `collect_dataset.py`, `run_cnn_test.py`**:
   - Xóa biến thừa `start_yaw_opt` và tham số không dùng `block_corridor`.
   - Xóa mô hình `bg_pillar_1`, `bg_pillar_2` và nhánh `show_pillars` không còn dùng trong `collect_dataset.py`.
   - Xóa import thừa `from gz.msgs.pose_pb2 import Pose` trong `run_cnn_test.py`.
   - Thay thế toàn bộ đường dẫn cứng `~/ros2_ws/src/xe_tu_hanh` trong `run_slam_test.py`, `run_cnn_test.py`, `save_map.sh` bằng đường dẫn động theo vị trí file (`__file__` / `BASH_SOURCE`).
   - Thêm `spin_thread=False` vào `tf2_ros.TransformListener` trong `avoid_obstacle.py` và `run_maze_test.py` để đồng bộ `use_sim_time`.

### 2.4. Khắc phục lỗi xe đi lòng vòng (`circling / looping`) trong [`xe_tu_hanh/avoid_obstacle.py`](xe_tu_hanh/avoid_obstacle.py)
1. **Phá khóa hướng rẽ `same_turn_streak` khi đi gần tường/trụ:**
   - Trước đây xe chỉ đảo chiều rẽ sau `same_turn_streak_limit` lần nếu **cả 2 bên** đều rộng `>= 0.80 m` (`both_sides_open_dist`), dẫn tới khi đi men tường hoặc quanh trụ (1 bên `< 0.80 m`), xe bị khóa chết một chiều rẽ và đi vòng tròn quanh trụ.
   - Đã bổ sung quy tắc: khi `same_turn_streak >= streak_limit + 2` và phía đối diện có khoảng trống an toàn `>= min_alt_turn_clearance` (`0.50 m`), xe chủ động đảo chiều rẽ để thoát quỹ đạo khép kín.
2. **Bổ sung bộ phát hiện quỹ đạo đi lòng vòng (`_is_looping_in_window`):**
   - Theo dõi tổng quãng đường thực đi (`path_len`), độ dịch chuyển tịnh (`net_disp`) và tổng góc quay tích lũy (`cum_yaw`) trong cửa sổ `loop_window_sec = 14.0 s`.
   - Nếu xe di chuyển `>= 2.20 m` nhưng độ dịch chuyển tịnh `< 0.55 m` (hoặc quay tổng cộng `> 380°` quanh một vùng hẹp), Node A tự động kích hoạt chuyển trạng thái thoát vòng lặp (`loop/circling trajectory detected -> escaping`).
3. **Đồng bộ hệ tọa độ `world` cho bộ đếm ô & kết nối topic `/goal`:**
   - `avoid_obstacle` nay đã subscribe trực tiếp `/goal` (`geometry_msgs/msg/PoseStamped` từ `goal_manager`). Khi chạy mê cung và đã thăm hết các ô (hoặc biết ô đích), BFS tự động hướng thẳng về ô chứa `/goal` thay vì reset ngẫu nhiên và đi lòng vòng.
4. **Đưa các hằng số cứng vào YAML (`avoid_params.yaml` & `avoid_params_maze.yaml`):**
   - `min_alt_turn_clearance`, `loop_window_sec`, `loop_min_travel_m`, `loop_max_net_disp_m`, `emerg_reverse_speed`, `max_linear_clamp`, `max_angular_clamp`.

---

## 3. Kết Quả Kiểm Thử Sau Khi Dọn Dẹp & Sửa Lỗi
1. **`colcon build --packages-select xe_tu_hanh`**: Thành công (`2.14s`), không có cảnh báo.
2. **Kiểm tra biên dịch Python (`py_compile`)**: 100% file trong `xe_tu_hanh/`, `launch/`, `scripts/` biên dịch sạch.
3. **Kiểm tra nhanh mô hình CNN (`eval_cnn_holdout.py` trên `dataset_test3033`)**: Đạt **97.20%** (486/500 mẫu đúng, 0 mẫu bị nhầm thành `none`).
4. **Kiểm thử tích hợp toàn hệ thống (`sim.launch.py avoid:=true cnn:=true slam:=true`)**:
   - Đầy đủ các topic cốt lõi: `/clock`, `/scan`, `/odom`, `/imu`, `/camera/image_raw`, `/cmd_vel`, `/map`, `/obstacle_class`, `/avoid_state`, `/goal` (`Publisher: 1, Subscription: 1`).
   - Xe di chuyển mượt, **0 va chạm**, lưu bản đồ `.pgm` + `.yaml` qua `scripts/save_map.sh` thành công.
