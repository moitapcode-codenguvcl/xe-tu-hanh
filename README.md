# Xe tự hành 4 bánh — Demo thành phố (`xe_tu_hanh`, ROS 2 Lyrical + Gazebo Sim)

Thành phố 21×21 ô (≈ 29 m), 2 bệnh viện, 2 trường, 6 chỗ làm, 6 nhà. Xe tự lái né vật cản bằng LiDAR + CNN nhận diện người/xe và tự tối ưu lộ trình theo điểm bạn chọn.

## Chạy nhanh
```bash
cd ~/ros2_ws && colcon build --packages-select xe_tu_hanh && source install/setup.bash
~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 1         # Gazebo 3D + Bảng điều khiển
~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 2         # Không cửa sổ Gazebo (nhẹ nhất)
RTF=3 SLAM=1 ~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 2  # Chạy nhanh 3x + bật SLAM
```

## Bảng điều khiển
- Click điểm (BV đỏ `+`, trường vàng `T`, chỗ làm xanh dương `W`, nhà xanh lá `H`) để chọn/bỏ chọn; lăn chuột để zoom, kéo chuột phải để di chuyển bản đồ.
- Nút preset 1-click: **Demo 4 điểm** (chế độ Ưu tiên), **Khẩn cấp BV** (chế độ Khẩn cấp), **Vừa bản đồ**.
- Hiển thị trực tiếp kết quả phân loại **CNN** (`Người`, `Xe`, `Hộp`, `Trụ`, `Trống`) và trạng thái tránh vật cản.

| Chế độ | Quy tắc |
|---|---|
| **Thường** | Đi theo thứ tự chọn; điểm nằm trên đường đi thì tính là đã ghé. |
| **Ưu tiên** | Cực tiểu hoá Σ trọng số × quãng đường tới điểm; có thể tiện đường ghé. |
| **Khẩn cấp** | Thứ tự cứng: mức giảm dần → điểm tăng mức sau → BV/trường → thứ tự chọn. |

## Kiểm thử nhanh
```bash
cd ~/ros2_ws/src/xe_tu_hanh && PYTHONPATH=. python3 -m pytest -q test/test_route_planner.py test/test_planner.py
```
