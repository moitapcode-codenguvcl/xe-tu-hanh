#!/usr/bin/env bash
# Demo thanh pho (xe_tu_hanh). Dung: [SLAM=1] [RTF=3] demo.sh [1|2]
#   1 = Gazebo 3D + Bang dieu khien    2 = Khong cua so Gazebo + Bang dieu khien
set -e

source /opt/ros/lyrical/setup.bash
[ -f "$HOME/ros2_ws/install/setup.bash" ] && source "$HOME/ros2_ws/install/setup.bash"
[ -f "$HOME/venvs/xe/bin/activate" ] && source "$HOME/venvs/xe/bin/activate"

export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export QT_QPA_PLATFORM=xcb
export RCUTILS_LOGGING_SEVERITY_THRESHOLD=ERROR
export GZ_VERBOSE=0

CHOICE="${1:-}"
if [ -z "$CHOICE" ]; then
  echo "  [1] Thanh pho + Gazebo 3D + Bang dieu khien"
  echo "  [2] Thanh pho, khong Gazebo GUI + Bang dieu khien"
  read -r -p "Chon [1-2, Enter=1]: " CHOICE
  CHOICE="${CHOICE:-1}"
fi

for pat in '[g]z-sim' '[g]z sim' '[p]arameter_bridge' '[a]void_obstacle' '[c]lassify_obstacle' '[c]ontrol_panel' '[g]oal_manager' '[s]lam_toolbox'; do
  pkill -9 -f "$pat" 2>/dev/null || true
done
sleep 0.4

case "$CHOICE" in
  1) GUI=true ;;
  2) GUI=false ;;
  *) echo "Lua chon khong hop le: $CHOICE (chon 1 hoac 2)" >&2; exit 1 ;;
esac

LOG="$HOME/.ros/xe_demo.log"
mkdir -p "$(dirname "$LOG")"
echo "Dang chay mo phong Xe tu hanh (SLAM=${SLAM:-false}, RTF=${RTF:-2.0})... Ctrl+C de dung."

set +e
ros2 launch xe_tu_hanh sim.launch.py gui:=$GUI panel:=true avoid:=true cnn:=true \
  slam:="${SLAM:-false}" rtf:="${RTF:-2.0}" >"$LOG" 2>&1
RC=$?
set -e

if [ "$RC" -ne 0 ] && [ "$RC" -ne 130 ]; then
  echo "Loi khoi chay (ma $RC). Chi tiet cuoi cung trong $LOG:" >&2
  tail -n 20 "$LOG" >&2
  exit "$RC"
fi
