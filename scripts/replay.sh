#!/usr/bin/env bash
# Follow the actual indoor survey; preparation never requests motion.
set -Eeuo pipefail
trap 'rc=$?; printf "\n回放启动/日志异常：%s 第 %s 行，退出码 %s。\n" "${BASH_SOURCE[0]}" "$LINENO" "$rc" >&2' ERR
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
owned() {
  [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.project"}}' "$1")" == shan504/louti ]] \
    || die "$1 does not belong to this indoor project."
}
[[ $# -ge 1 ]] || die 'Usage: replay.sh start|restart MAP [--route NAME] [--detach] [--supervised-no-collision] | run | pause | cancel | logs | status | stop'
action="$1"; shift
docker info >/dev/null 2>&1 || die 'Docker access denied. Run sudo -v and export the indoor runtime/bin on PATH.'
export LOUTI_EXECUTION_MODE=replay
case "$action" in
  start|restart)
    [[ $# -ge 1 && $# -le 5 ]] || die 'Use start/restart MAP_NAME [--route NAME] [--detach] [--supervised-no-collision].'
    map_name="$1"
    shift
    [[ "$map_name" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die 'Invalid indoor map name.'
    if docker inspect louti-teach >/dev/null 2>&1; then
      die 'Finish teaching first; no recording or odometry process was stopped.'
    fi
    launch_args=("$map_name")
    detached=false
    # This mode is explicit for this invocation, never inherited accidentally.
    export LOUTI_REPLAY_COLLISION_MODE=checked
    export LOUTI_REPLAY_ROUTE=''
    inspect_args=()
    while [[ $# -gt 0 ]]; do
      option="$1"; shift
      case "$option" in
        --route)
          [[ $# -gt 0 && -z "$LOUTI_REPLAY_ROUTE" && "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die 'Use --route NAME once.'
          export LOUTI_REPLAY_ROUTE="$1"; shift
          [[ -s "$root/runtime/patrol/taught/$LOUTI_REPLAY_ROUTE.json" ]] || die 'Named route is missing; old survey will not be used.'
          inspect_args=(--route "/project-code/runtime/patrol/taught/$LOUTI_REPLAY_ROUTE.json") ;;
        --detach)
          [[ "$detached" == false ]] || die 'Duplicate --detach.'
          detached=true; launch_args+=(--detach) ;;
        --supervised-no-collision)
          [[ "$LOUTI_REPLAY_COLLISION_MODE" == checked ]] || die 'Duplicate --supervised-no-collision.'
          export LOUTI_REPLAY_COLLISION_MODE=supervised ;;
        *) die "Unknown replay option: $option" ;;
      esac
    done
    map="$root/runtime/patrol/maps/$map_name"
    [[ ! -L "$root/runtime" && ! -L "$map" && -s "$map/map.npz" && -s "$map/metadata.json" ]] \
      || die 'Existing indoor map is missing; no running session was stopped.'
    docker image inspect louti:patrol >/dev/null 2>&1 || die 'Existing louti:patrol image is required.'
    docker image inspect louti:elevator >/dev/null 2>&1 || die 'Existing louti:elevator image is required.'
    # Verify saved geometry offline before stopping a working session. No ROS
    # graph, hardware network, map write or build is involved.
    printf '%s\n' '[1/3] 正在读取保存地图与原始轨迹……'
    docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$map,dst=/patrol-map,readonly" \
      --entrypoint /bin/bash louti:patrol /project-code/docker/elevator-entrypoint.sh \
      python3 /project-code/scripts/inspect_replay.py /patrol-map "${inspect_args[@]}"
    switch=false
    if docker inspect louti-patrol >/dev/null 2>&1; then
      owned louti-patrol
      existing_mode="$(docker inspect -f '{{index .Config.Labels "io.louti.execution"}}' louti-patrol)"
      existing_map="$(docker inspect -f '{{index .Config.Labels "io.louti.map"}}' louti-patrol)"
      [[ "$existing_mode" == replay && "$existing_map" == "$map_name" && "$action" == start ]] || switch=true
      existing_collision="$(docker inspect -f '{{index .Config.Labels "io.louti.collision"}}' louti-patrol)"
      [[ -n "$existing_collision" && "$existing_collision" != '<no value>' ]] || existing_collision=checked
      [[ "$existing_collision" == "$LOUTI_REPLAY_COLLISION_MODE" ]] || switch=true
      existing_route="$(docker inspect -f '{{index .Config.Labels "io.louti.route"}}' louti-patrol)"
      [[ "$existing_route" != '<no value>' ]] || existing_route=''
      [[ "$existing_route" == "$LOUTI_REPLAY_ROUTE" ]] || switch=true
    fi
    if docker inspect louti-indoor >/dev/null 2>&1; then
      owned louti-indoor
      [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.backend"}}' louti-indoor)" == elevator ]] \
        || die 'Stop the other indoor backend normally before switching to replay.'
      profile="$(docker inspect -f '{{index .Config.Labels "io.louti.profile"}}' louti-indoor)"
      [[ "$profile" == replay && "$action" == start ]] || switch=true
    fi
    # A fresh low-load LIO session removes accumulated old scans. Its new
    # coordinate epoch is re-registered to the immutable saved map/start.
    if [[ "$switch" == true || "$action" == restart ]]; then
      printf '%s\n' '[2/3] 正在停止旧室内进程，准备清除积压扫描……'
      bash "$root/scripts/patrol.sh" shutdown
    fi
    export LOUTI_RUNTIME_PROFILE=replay
    printf '%s\n' '[3/3] 正在启动连续复走；随后直接显示实时运行日志。'
    bash "$root/scripts/patrol.sh" start "${launch_args[@]}"
    ;;
  run|pause|cancel)
    [[ $# -eq 0 ]] || die "$action takes no arguments."
    owned louti-patrol
    [[ "$(docker inspect -f '{{.State.Running}}' louti-patrol)" == true ]] || die 'Replay is not running.'
    [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.execution"}}' louti-patrol)" == replay ]] \
      || die 'This session is not saved-trajectory replay.'
    command="$action"
    [[ "$action" != run ]] || command=start
    docker exec louti-patrol bash /project-code/docker/elevator-entrypoint.sh \
      ros2 topic pub --once /louti/patrol/action std_msgs/msg/String "{data: $command}"
    exec bash "$root/scripts/patrol.sh" logs
    ;;
  logs|status)
    [[ $# -eq 0 ]] || die "$action takes no arguments."
    exec bash "$root/scripts/patrol.sh" "$action"
    ;;
  stop)
    [[ $# -eq 0 ]] || die 'stop takes no arguments.'
    exec bash "$root/scripts/patrol.sh" shutdown
    ;;
  *) die "Unknown replay action: $action" ;;
esac
