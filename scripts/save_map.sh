#!/usr/bin/env bash
# Save both 2D OccupancyGrid (.pgm + .yaml) via nav2_map_server and PoseGraph (.posegraph + .data) via slam_toolbox.
# Usage: ./save_map.sh [map_name] [output_dir]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAP_NAME="${1:-room_map}"
DEFAULT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/maps"
OUT_DIR="${2:-$DEFAULT_DIR}"

mkdir -p "$OUT_DIR"
TARGET_PREFIX="${OUT_DIR}/${MAP_NAME}"

echo "[save_map] 1/2 Saving OccupancyGrid (.pgm + .yaml) to ${TARGET_PREFIX}.pgm / ${TARGET_PREFIX}.yaml ..."
ros2 run nav2_map_server map_saver_cli \
  -t /map \
  -f "$TARGET_PREFIX" \
  --ros-args \
  -p use_sim_time:=true \
  -p save_map_timeout:=10.0 \
  -p map_subscribe_transient_local:=true

echo "[save_map] 2/2 Serializing slam_toolbox pose graph to ${TARGET_PREFIX}.posegraph / ${TARGET_PREFIX}.data ..."
ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph "{filename: '${TARGET_PREFIX}'}"

echo "[save_map] Done! Saved files:"
ls -lh "${TARGET_PREFIX}".*
