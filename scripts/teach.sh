#!/usr/bin/env bash
# Re-teach a continuous route in a saved map; the remote owns all motion.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ $# -ge 2 ]] || die 'Usage: bash scripts/teach.sh MAP_NAME NEW_ROUTE_NAME [--resilient] [--optimize-stairs]'
map_name="$1"; route_name="$2"
shift 2
record_args=()
for option in "$@"; do
  case "$option" in
    --resilient|--optimize-stairs) record_args+=("$option") ;;
    *) die "Unknown recording option: $option" ;;
  esac
done
for name in "$map_name" "$route_name"; do
  [[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die 'Invalid map/route name.'
done
map="$root/runtime/patrol/maps/$map_name"
[[ ! -L "$root/runtime" && ! -L "$map" && -s "$map/metadata.json" && -s "$map/map.npz" ]] || die 'Saved map is missing.'
[[ ! -L "$root/runtime/patrol" && ! -L "$root/runtime/patrol/taught" ]] || die 'Route storage must stay in this indoor checkout.'
[[ ! -e "$root/runtime/patrol/taught/$route_name.json" ]] || die 'Route name already exists; choose another name.'
docker info >/dev/null 2>&1 || die 'Docker access denied. Run sudo -v first.'
docker image inspect louti:patrol >/dev/null 2>&1 || die 'Existing louti:patrol image is required.'
docker image inspect louti:elevator >/dev/null 2>&1 || die 'Existing louti:elevator image is required.'
if docker inspect louti-teach >/dev/null 2>&1; then
  die 'A teaching container already exists; finish that recording first.'
fi
# Validate the existing map before stopping any current indoor process.
docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
  --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$root,dst=/project-code,readonly" \
  --mount "type=bind,src=$map,dst=/patrol-map,readonly" \
  --entrypoint /bin/bash louti:patrol /project-code/docker/elevator-entrypoint.sh \
  python3 -c 'from louti_bringup.patrol_map import PatrolMap; PatrolMap("/patrol-map"); print("原地图校验通过；只另存新轨迹。")'
unset LOUTI_EXECUTION_MODE LOUTI_REPLAY_COLLISION_MODE LOUTI_REPLAY_ROUTE
bash "$root/scripts/patrol.sh" shutdown
export LOUTI_RUNTIME_PROFILE=replay
bash "$root/scripts/elevator.sh" start
mkdir -p "$root/runtime/patrol/taught" "$root/runtime/teach"
mkdir -p "$root/runtime/teach/ros" "$root/runtime/teach/logs"
args=()
[[ ! -s "$root/config/local/cyclonedds.xml" ]] || args=(-e CYCLONEDDS_URI=file:///project-config/local/cyclonedds.xml)
printf '%s\n' '开始仅遥控录制。等待下方“录制已开始”，到终点输入 q 回车保存。'
# Foreground TTY keeps q/Enter and live recording output in the same terminal.
# This container starts no mission, follower, arm service or velocity publisher.
docker run --rm -it --name louti-teach --label io.louti.project=shan504/louti \
  --label io.louti.component=teach --init --network host --ipc host \
  --cap-drop=ALL --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e TZ=Asia/Shanghai \
  -e HOME=/runtime/teach -e ROS_HOME=/runtime/teach/ros -e ROS_LOG_DIR=/runtime/teach/logs \
  "${args[@]}" --mount "type=bind,src=$root,dst=/project-code,readonly" \
  --mount "type=bind,src=$root/config,dst=/project-config,readonly" \
  --mount "type=bind,src=$root/runtime,dst=/runtime" \
  --mount "type=bind,src=$map,dst=/patrol-map,readonly" \
  --entrypoint /bin/bash louti:patrol /project-code/docker/elevator-entrypoint.sh \
  flock -n /runtime/navigation.lock python3 -u /project-code/scripts/teach_route.py \
  --map /patrol-map --output "/runtime/patrol/taught/$route_name.json" "${record_args[@]}"
printf '保存完成。返回原起点和朝向后执行：bash scripts/replay.sh restart %s --route %s --supervised-no-collision\n' "$map_name" "$route_name"
