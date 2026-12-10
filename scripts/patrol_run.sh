#!/usr/bin/env bash
# Starts data processing and the guarded operator interface. Never auto-arms.
set -euo pipefail
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy ALL_PROXY all_proxy
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$HOME" "$ROS_HOME" "$ROS_LOG_DIR" /runtime/patrol/missions
exec 9>/runtime/navigation.lock
flock -n 9 || { echo 'Another indoor navigation session owns navigation.lock.' >&2; exit 1; }
children=()
mode="${LOUTI_EXECUTION_MODE:-patrol}"
[[ "$mode" == patrol || "$mode" == replay ]] || { echo 'Invalid execution mode.' >&2; exit 1; }
cleanup() {
  trap - EXIT INT TERM
  kill -INT "${children[@]}" 2>/dev/null || true
  wait "${children[@]}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
nice -n 5 python3 -m louti_bringup.patrol_localization --map /patrol-map --initial-pose-mode saved-start --runtime-profile "$mode" &
children+=("$!")
python3 -m louti_bringup.patrol_mission --map /patrol-map --execution-mode "$mode" &
children+=("$!")
display_args=()
cloud_args=()
if [[ "$mode" == replay ]]; then
  display_args=(--replay)
  cloud_args=(--no-live-cloud)
fi
nice -n 10 python3 /project-code/visualization/patrol_display.py --map /patrol-map "${display_args[@]}" &
children+=("$!")
nice -n 10 python3 /project-code/visualization/elevator_display.py --patrol "${cloud_args[@]}" &
children+=("$!")
nice -n 10 ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
  port:=8766 address:=0.0.0.0 num_threads:=2 \
  'capabilities:=[clientPublish,connectionGraph]' \
  'client_topic_whitelist:=[^/louti/patrol/(goal|initialpose|floor|action)$]' \
  'topic_whitelist:=[^/louti/patrol/.*, ^/louti/visualization/.*, ^/louti/localization_valid$, ^/louti/localization_status$, ^/louti/gate_status$, ^/louti/armed$, ^/louti/sensor_clock_valid$, ^/louti/session_id$]' &
children+=("$!")
wait -n "${children[@]}"
