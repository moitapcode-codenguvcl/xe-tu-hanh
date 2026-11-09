#!/usr/bin/env bash
# ==============================================================================
# 1-Click Demo Launcher cho Do An Xe Tu Hanh 4 Banh (xe_tu_hanh)
# Cach dung:
#   ~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh        (Hien menu chon 1..4)
#   ~/ros2_ws/src/xe_tu_hanh/scripts/demo.sh 1      (Chay ngay kich ban 1)
# ==============================================================================
set -e

source /opt/ros/lyrical/setup.bash
if [ -f "$HOME/ros2_ws/install/setup.bash" ]; then
  source "$HOME/ros2_ws/install/setup.bash"
fi
if [ -f "$HOME/venvs/xe/bin/activate" ]; then
  source "$HOME/venvs/xe/bin/activate"
fi

export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export QT_QPA_PLATFORM=xcb

CHOICE="${1:-}"
if [ -z "$CHOICE" ]; then
  echo "======================================================================"
  echo "   TRUNG TAM DEMO XE TU HANH 4 BANH (ROS 2 Lyrical + Gazebo Sim 10.5)"
  echo "======================================================================"
  echo "  [1] Me cung 6x6 + Bang Dieu Khien 2D + Vat can + CNN + SLAM (Mac dinh)"
  echo "  [2] Phong chuan 8x8m + Nguoi/Xe (CNN 5 lop) + Bang Dieu Khien 2D"
  echo "  [3] Me cung 6x6 + Mo ca cua so Gazebo 3D (gui:=true) + Bang Dieu Khien"
  echo "  [4] Chay kiem thu tu dong nhanh (Unit test + Goal test < 35 giay)"
  echo "======================================================================"
  read -r -p "Chon che do [1-4, Enter=1]: " CHOICE
  CHOICE="${CHOICE:-1}"
fi

# Don dep cac tien trinh Gazebo/ROS cu neu con sot
for pat in '[g]z-sim' '[g]z sim' '[r]viz2' '[p]arameter_bridge' '[a]void_obstacle' '[c]lassify_obstacle' '[c]ontrol_panel' '[g]oal_manager' '[s]lam_toolbox'; do
  pkill -9 -f "$pat" 2>/dev/null || true
done
sleep 1

case "$CHOICE" in
  1)
    echo ">>> Khoi chay Kich ban [1]: Me cung 6x6 + Bang Dieu Khien 2D + CNN + SLAM..."
    exec ros2 launch xe_tu_hanh sim.launch.py \
      layout:=maze seed:=0 \
      start_cell:="0,0" goal_cell:="5,5" \
      obstacles:=4 obstacle_seed:=3 \
      avoid:=true cnn:=true slam:=true panel:=true
    ;;
  2)
    echo ">>> Khoi chay Kich ban [2]: Phong chuan 8x8m + Nhan dien Nguoi/Xe (CNN) + Bang Dieu Khien..."
    exec ros2 launch xe_tu_hanh sim.launch.py \
      layout:=room seed:=0 special:=4 \
      start:="0.0,0.0,0.0" goal:="2.8,2.8" \
      avoid:=true cnn:=true slam:=true panel:=true
    ;;
  3)
    echo ">>> Khoi chay Kich ban [3]: Me cung 6x6 + Cua so Gazebo 3D (gui:=true) + Bang Dieu Khien..."
    exec ros2 launch xe_tu_hanh sim.launch.py \
      layout:=maze seed:=0 \
      start_cell:="0,0" goal_cell:="5,5" \
      obstacles:=4 obstacle_seed:=3 \
      gui:=true avoid:=true cnn:=true slam:=true panel:=true
    ;;
  4)
    echo ">>> Chay kiem thu tu dong nhanh (pytest + run_goal_test.py)..."
    cd "$HOME/ros2_ws"
    pytest -q src/xe_tu_hanh/test/test_planner.py
    python3 src/xe_tu_hanh/scripts/run_goal_test.py \
      --seed 0 --start-cell 0,0 --goal-cell 0,2 \
      --dynamic-goal-cell 2,0 --reset-before-dynamic --no-slam --timeout 60
    ;;
  *)
    echo "Lua chon khong hop le: $CHOICE (chon 1, 2, 3 hoac 4)"
    exit 1
    ;;
esac
