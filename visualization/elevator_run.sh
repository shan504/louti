#!/usr/bin/env bash
# Separate ROS2 display sidecar. Never starts mapping, SCAN, or robot control.
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy ALL_PROXY all_proxy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$HOME" "$ROS_HOME" "$ROS_LOG_DIR"
children=()
cleanup() {
  trap - EXIT INT TERM
  kill -INT "${children[@]}" 2>/dev/null || true
  wait "${children[@]}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
nice -n 10 python3 /project-code/visualization/elevator_display.py &
children+=("$!")
nice -n 10 ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
  port:=8766 address:=0.0.0.0 num_threads:=2 \
  'capabilities:=[connectionGraph]' \
  'topic_whitelist:=[/louti/visualization/.*, /louti/localization_valid, /louti/localization_status, /louti/sensor_clock_valid, /louti/sensor_clock_status, /louti/lio/path, /louti/session_id]' &
children+=("$!")
wait -n "${children[@]}"
