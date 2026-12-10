#!/usr/bin/env bash
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy ALL_PROXY all_proxy
mkdir -p "$HOME" "$ROS_HOME" "$ROS_LOG_DIR"
children=()
cleanup() {
  trap - EXIT INT TERM
  kill -INT "${children[@]}" 2>/dev/null || true
  wait "${children[@]}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
python3 /visualization/indoor_display.py &
children+=("$!")
ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
  port:=8766 address:=0.0.0.0 \
  'capabilities:=[connectionGraph]' 'topic_whitelist:=[/louti/.*]' &
children+=("$!")
wait -n "${children[@]}"
