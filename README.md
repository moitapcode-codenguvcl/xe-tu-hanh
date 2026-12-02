# Xe tự hành 4 bánh — Demo thành phố (`xe_tu_hanh`, ROS 2 Lyrical + Gazebo Sim)

Một kịch bản duy nhất: thành phố 21×21 ô (≈ 29 m), 2 bệnh viện, 2 trường, 6 chỗ làm, 6 nhà. Xe tự lái (né vật cản bằng LiDAR, SLAM, CNN) đi qua các điểm bạn chọn.

## Chạy
```bash
cd ~/ros2_ws && colcon build --packages-select xe_tu_hanh && source install/setup.bash
~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 1   # có Gazebo 3D + bảng điều khiển
~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 2   # không cửa sổ Gazebo
RTF=3 ~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 2   # chạy nhanh hơn thời gian thực
```

## Bảng điều khiển
- Click vào điểm (BV đỏ `+`, trường vàng `T`, chỗ làm xanh dương `W`, nhà xanh lá `H`) để chọn / bỏ chọn; lăn chuột để zoom, kéo chuột phải để di chuyển bản đồ.
- Mỗi lần chọn / bỏ / đổi chế độ / đổi mức đều tính lại lộ trình từ vị trí hiện tại; điểm tới rồi tự gỡ khỏi danh sách.
- Mỗi dòng: **▲ ▼** đổi mức ưu tiên (0–3), **✕** bỏ chọn.

| Chế độ | Quy tắc |
|---|---|
| **Thường** | Đi theo thứ tự chọn; điểm nằm trên đường đi thì tính là đã ghé. |
| **Ưu tiên** | Cực tiểu hoá Σ trọng số × quãng đường tới điểm. Trọng số = `4^mức` × (3 nếu BV/trường, 1 nếu khác) × (hệ số chọn sớm). Có thể tiện đường ghé. |
| **Khẩn cấp** | Thứ tự cứng: mức giảm dần → điểm tăng mức sau lên trước → BV/trường → thứ tự chọn. Không ghé ngang đường. Chèn BV/trường mới thì đi trước chỗ làm / nhà. |

## Cấu trúc
- `xe_tu_hanh/city_world.py` — sinh thế giới SDF + danh sách POI + đồ thị ô.
- `xe_tu_hanh/route_planner.py` — thuật toán thứ tự (thuần Python, có test).
- `xe_tu_hanh/goal_manager.py` — giữ danh sách điểm chọn, phát `/goal`, `/planned_path`, `/trip_state`; lệnh nhận qua `/control_cmd` (`toggle_stop`, `set_mode`, `bump`, `clear`).
- `xe_tu_hanh/avoid_obstacle.py` (né vật cản + bám `/goal`), `classify_obstacle.py` (CNN), `control_panel.py` (GUI).
- Tốc độ: `config/avoid_params_maze.yaml` (`max_linear_speed` 0.9 m/s) và `models/xe_tu_hanh/model.sdf` (DiffDrive 1.0 m/s).

## Kiểm thử nhanh
```bash
cd ~/ros2_ws/src/xe_tu_hanh && PYTHONPATH=. python3 -m pytest -q test/test_route_planner.py test/test_planner.py
```
