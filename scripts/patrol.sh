#!/usr/bin/env bash
# Saved-map, floor-selectable indoor patrol. All writes stay in this checkout.
set -Eeuo pipefail
trap 'rc=$?; printf "\n室内运行命令异常：%s 第 %s 行，退出码 %s。\n" "${BASH_SOURCE[0]}" "$LINENO" "$rc" >&2' ERR
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
container=louti-patrol
image=louti:patrol
execution_mode="${LOUTI_EXECUTION_MODE:-patrol}"
collision_mode="${LOUTI_REPLAY_COLLISION_MODE:-checked}"
replay_route="${LOUTI_REPLAY_ROUTE:-}"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
name_ok() { [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die 'Use a short map name with letters, digits, _ or -.'; }
[[ "$execution_mode" == patrol || "$execution_mode" == replay ]] || die 'Invalid indoor execution mode.'
[[ "$collision_mode" == checked || "$collision_mode" == supervised ]] || die 'Invalid replay collision mode.'
[[ "$execution_mode" == replay || "$collision_mode" == checked ]] || die 'Supervised collision mode is replay-only.'
if [[ -n "$replay_route" ]]; then
  [[ "$execution_mode" == replay && "$replay_route" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || die 'Named routes are replay-only.'
fi
owned() {
  [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.project"}}' "$1")" == shan504/louti ]] \
    || die "$1 is not owned by the indoor project."
}
usage() {
  printf '%s\n' 'Usage: bash scripts/patrol.sh deps | self-test | prepare RUN_DIRECTORY MAP_NAME | repair SOURCE_MAP NEW_MAP | refine SOURCE_MAP NEW_MAP | start MAP_NAME [--detach] | restart MAP_NAME [--detach] | status | logs | raw-logs | stop | shutdown'
}
[[ $# -ge 1 ]] || { usage; exit 1; }
action="$1"; shift
follow_logs=true
if [[ "$action" == start || "$action" == restart ]]; then
  if [[ $# -eq 2 && "$2" == --detach ]]; then
    follow_logs=false
    set -- "$1"
  elif [[ $# -ne 1 ]]; then
    die "$action requires MAP_NAME and optional --detach."
  fi
fi
docker info >/dev/null 2>&1 || die 'Docker access denied. Run sudo -v and export the project runtime/bin on PATH.'
[[ ! -L "$root/runtime" ]] || die 'The indoor runtime directory must not be a symlink.'
case "$action" in
  repair|refine)
    [[ $# -eq 2 ]] || die "$action requires SOURCE_MAP and NEW_MAP."
    name_ok "$1"; name_ok "$2"
    source_map="$root/runtime/patrol/maps/$1"
    [[ -s "$source_map/metadata.json" && -s "$source_map/map.npz" && ! -L "$source_map" ]] || die 'Prepared source map is absent.'
    [[ ! -e "$root/runtime/patrol/maps/$2" ]] || die 'Destination map exists; original and existing repaired maps are preserved.'
    if docker inspect "$container" >/dev/null 2>&1; then
      owned "$container"
      [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]] || die 'Stop patrol first to preserve a stable goal queue.'
    fi
    docker image inspect "$image" >/dev/null 2>&1 || die 'Patrol image is absent.'
    processor=repair_patrol_map.py
    options=(--queue-name last_session)
    if [[ "$action" == refine ]]; then
      processor=refine_patrol_map.py
      options=(--obstacle-inflation-m 0.02)
    fi
    docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
      -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$root/runtime,dst=/project-code/runtime" \
      --entrypoint /bin/bash "$image" /project-code/docker/elevator-entrypoint.sh \
      python3 "/project-code/scripts/$processor" \
      --source "/project-code/runtime/patrol/maps/$1" --name "$2" --root /project-code "${options[@]}"
    ;;
  restart)
    [[ $# -eq 1 ]] || die 'restart requires MAP_NAME.'
    name_ok "$1"
    map="$root/runtime/patrol/maps/$1"
    [[ -s "$map/metadata.json" && -s "$map/map.npz" && ! -L "$map" ]] || die 'Prepared map is absent; existing patrol was not stopped.'
    docker image inspect "$image" >/dev/null 2>&1 || die 'Patrol image is absent; existing patrol was not stopped.'
    # Restart only the indoor operator/localization container. Keep the live
    # Elevator session and its coordinate epoch; start remains DISARMED.
    bash "$root/scripts/patrol.sh" stop
    if [[ "$follow_logs" == true ]]; then
      exec bash "$root/scripts/patrol.sh" start "$1"
    fi
    exec bash "$root/scripts/patrol.sh" start "$1" --detach
    ;;
  deps)
    [[ $# -eq 0 ]] || die 'deps takes no arguments.'
    docker image inspect louti:foxglove >/dev/null 2>&1 || die 'Existing indoor louti:foxglove image is required.'
    args=()
    for key in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; do
      [[ -z "${!key:-}" ]] || args+=(--build-arg "$key=${!key}")
    done
    docker build --network host "${args[@]}" -t "$image" -f "$root/docker/Dockerfile.patrol" "$root"
    bash "$root/scripts/patrol.sh" self-test
    ;;
  self-test)
    [[ $# -eq 0 ]] || die 'self-test takes no arguments.'
    docker image inspect "$image" >/dev/null 2>&1 || die 'Patrol image is absent.'
    docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" \
      -e ROS_DOMAIN_ID=197 -e ROS_LOCALHOST_ONLY=1 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
      -e HOME=/tmp/louti-test -e ROS_HOME=/tmp/louti-test/ros -e ROS_LOG_DIR=/tmp/louti-test/logs \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --entrypoint /bin/bash "$image" /project-code/docker/elevator-entrypoint.sh \
      python3 /project-code/tests/ros_patrol_smoke.py
    ;;
  prepare)
    [[ $# -eq 2 ]] || die 'prepare requires RUN_DIRECTORY and MAP_NAME.'
    name_ok "$2"
    run="$(realpath -e -- "$1")"
    [[ "$run" == "$root"/runtime/elevator/run_* && -d "$run/pcd" && -d "$run/config" ]] \
      || die 'Select a saved run inside this indoor repository runtime/elevator/run_*.'
    [[ ! -e "$root/runtime/patrol/maps/$2" ]] || die 'Map name already exists; use another name. Existing maps are preserved.'
    docker image inspect "$image" >/dev/null 2>&1 || die 'Run bash scripts/patrol.sh deps once first.'
    mkdir -p "$root/runtime/patrol/maps"
    docker run --rm --network none --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1 \
      -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$root/runtime,dst=/project-code/runtime" \
      --entrypoint /bin/bash "$image" /project-code/docker/elevator-entrypoint.sh \
      python3 /project-code/scripts/prepare_patrol_map.py \
      --run "/project-code/${run#"$root/"}" --name "$2" --root /project-code
    ;;
  start)
    [[ $# -eq 1 ]] || die 'start requires MAP_NAME.'
    name_ok "$1"
    map="$root/runtime/patrol/maps/$1"
    [[ -s "$map/metadata.json" && -s "$map/map.npz" && ! -L "$map" ]] || die 'Prepare this indoor map first.'
    docker image inspect "$image" >/dev/null 2>&1 || die 'Run bash scripts/patrol.sh deps once first.'
    mkdir -p "$root/runtime/patrol" "$root/runtime/elevator/display"
    exec 8>"$root/runtime/patrol/start.lock"
    flock -n 8 || die 'Another patrol start is in progress.'
    if docker inspect "$container" >/dev/null 2>&1; then
      owned "$container"
      if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
        [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.map"}}' "$container")" == "$1" ]] \
          || die 'Another patrol map is running; stop it before choosing a different map.'
        running_mode="$(docker inspect -f '{{index .Config.Labels "io.louti.execution"}}' "$container")"
        [[ -n "$running_mode" && "$running_mode" != '<no value>' ]] || running_mode=patrol
        [[ "$running_mode" == "$execution_mode" ]] || die 'Another execution mode is running; use scripts/replay.sh start to switch safely.'
        running_collision="$(docker inspect -f '{{index .Config.Labels "io.louti.collision"}}' "$container")"
        [[ -n "$running_collision" && "$running_collision" != '<no value>' ]] || running_collision=checked
        [[ "$running_collision" == "$collision_mode" ]] || die 'Collision mode differs; use scripts/replay.sh restart with the requested mode.'
        running_route="$(docker inspect -f '{{index .Config.Labels "io.louti.route"}}' "$container")"
        [[ "$running_route" != '<no value>' ]] || running_route=''
        [[ "$running_route" == "$replay_route" ]] || die 'Named route differs; use scripts/replay.sh restart MAP --route NAME.'
        printf '%s\n' '巡检已在运行，保留当前定位和全部点位。'
        flock -u 8
        exec 8>&-
        if [[ "$follow_logs" == true ]]; then
          exec bash "$root/scripts/patrol.sh" logs
        fi
        exit 0
      fi
      docker rm "$container" >/dev/null
    fi
    if docker inspect louti-indoor >/dev/null 2>&1; then
      owned louti-indoor
      [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.backend"}}' louti-indoor)" == elevator ]] \
        || die 'Another indoor backend is present; stop its session normally first.'
      if [[ "$(docker inspect -f '{{.State.Running}}' louti-indoor)" != true ]]; then
        bash "$root/scripts/elevator.sh" start
      fi
    else
      bash "$root/scripts/elevator.sh" start
    fi
    # Exclusive lock is also held by the mission container for its full lifetime.
    ( flock -n 9 || die 'Another indoor navigation process is active.' ) 9>"$root/runtime/navigation.lock"
    bash "$root/scripts/louti" disarm
    if docker inspect louti-foxglove >/dev/null 2>&1; then
      owned louti-foxglove
      [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.component"}}' louti-foxglove)" == foxglove ]] \
        || die 'Unexpected component owns the indoor display container.'
      bash "$root/scripts/foxglove.sh" stop
    fi
    /usr/bin/python3 - <<'PY'
import socket
for port in (8766, 8767):
    with socket.socket() as stream:
        stream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: stream.bind(('0.0.0.0', port))
        except OSError: raise SystemExit(f'Indoor UI port {port} is occupied; no unrelated process was stopped.')
PY
    args=()
    [[ ! -s "$root/config/local/cyclonedds.xml" ]] \
      || args=(-e CYCLONEDDS_URI=file:///project-config/local/cyclonedds.xml)
    docker run -d --name "$container" --label io.louti.project=shan504/louti \
      --label io.louti.component=patrol --label "io.louti.map=$1" \
      --label "io.louti.execution=$execution_mode" \
      --label "io.louti.collision=$collision_mode" \
      --label "io.louti.route=$replay_route" \
      --init --network host --ipc host --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" --stop-signal SIGINT \
      --log-opt max-size=20m --log-opt max-file=3 \
      -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
      -e "LOUTI_EXECUTION_MODE=$execution_mode" \
      -e "LOUTI_REPLAY_COLLISION_MODE=$collision_mode" \
      -e "LOUTI_REPLAY_ROUTE=$replay_route" \
      -e HOME=/runtime/patrol/home -e ROS_HOME=/runtime/patrol/ros -e ROS_LOG_DIR=/runtime/patrol/logs \
      "${args[@]}" \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$root/config,dst=/project-config,readonly" \
      --mount "type=bind,src=$root/runtime,dst=/runtime" \
      --mount "type=bind,src=$root/runtime/elevator/display,dst=/display-state" \
      --mount "type=bind,src=$map,dst=/patrol-map,readonly" \
      --entrypoint /bin/bash "$image" /project-code/docker/elevator-entrypoint.sh \
      bash /project-code/scripts/patrol_run.sh
    if [[ "$execution_mode" == replay ]]; then
      if [[ "$collision_mode" == supervised ]]; then
        printf '%s\n' '人工监护复走：点云碰撞自动停车已关闭（含机身及前方扫掠检查）；操作者负责避障和停车。'
      fi
      printf '%s\n' '保存轨迹复走已准备，运动保持禁用。无需选楼层或添加目标。' \
        '机器狗放回建图起点并保持原朝向，静止等待自动定位。' \
        '面板：ws://192.168.1.230:8766；导入 visualization/foxglove_replay.json，点击开始复走。' \
        '也可在另一终端运行 bash scripts/replay.sh run；该命令会请求启用运动。'
    else
      printf '%s\n' '巡检界面已启动，运动保持禁用。连接 ws://192.168.1.230:8766；使用 visualization/foxglove_patrol.json。' \
      '先在运行 Foxglove 的同一台电脑打开 http://192.168.1.230:8767，完成点击时钟校准。' \
      '机器狗放回建图起点并保持原朝向；正在自动匹配保存的起点，定位就绪后添加目标并点击开始巡检。' \
      '实时日志：bash scripts/patrol.sh logs；原始日志：bash scripts/patrol.sh raw-logs'
    fi
    flock -u 8
    exec 8>&-
    if [[ "$follow_logs" == true ]]; then
      exec bash "$root/scripts/patrol.sh" logs
    fi
    ;;
  logs|status|raw-logs)
    [[ $# -eq 0 ]] || die "$action takes no arguments."
    owned "$container"
    if [[ "$action" == raw-logs ]]; then
      exec docker logs --follow --tail 100 "$container"
    fi
    if [[ "$action" == logs ]]; then
      exec /usr/bin/python3 -u "$root/scripts/runtime_logs.py"
    fi
    docker inspect -f 'State={{.State.Status}} Map={{index .Config.Labels "io.louti.map"}}' "$container"
    if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
      docker logs --tail 60 "$container"
      exit 0
    fi
    args=()
    terminal=()
    [[ "$action" != status ]] || args=(--once)
    if [[ "$action" == logs && -t 0 && -t 1 ]]; then
      terminal=(-it)
    fi
    exec docker exec "${terminal[@]}" -e TZ=Asia/Shanghai "$container" \
      bash /project-code/docker/elevator-entrypoint.sh \
      python3 -u /project-code/scripts/patrol_watch.py "${args[@]}"
    ;;
  stop|shutdown)
    [[ $# -eq 0 ]] || die "$action takes no arguments."
    if docker inspect "$container" >/dev/null 2>&1; then
      owned "$container"
    fi
    if docker inspect louti-indoor >/dev/null 2>&1; then
      owned louti-indoor
      if [[ "$(docker inspect -f '{{.State.Running}}' louti-indoor)" == true ]]; then
        printf '%s\n' '正在请求停止室内运动……'
        bash "$root/scripts/louti" disarm
      fi
    fi
    if docker inspect "$container" >/dev/null 2>&1; then
      owned "$container"
      printf '%s\n' '正在停止旧巡检进程 louti-patrol……'
      docker stop --time 15 "$container"
      mkdir -p "$root/runtime/patrol/logs"
      log_file="$root/runtime/patrol/logs/container-$(date -u +%Y%m%dT%H%M%S%NZ).log"
      docker inspect "$container" > "${log_file%.log}.inspect.json"
      if ! docker logs "$container" > "$log_file" 2>&1; then
        printf 'WARNING: 旧巡检容器日志备份失败，继续清理已停止容器。错误保存在：%s\n' "$log_file" >&2
        tail -n 5 "$log_file" >&2
      fi
      docker rm "$container"
    fi
    if [[ "$action" == shutdown ]] && docker inspect louti-indoor >/dev/null 2>&1; then
      printf '%s\n' '正在停止旧里程计 louti-indoor；已有保存地图不变……'
      bash "$root/scripts/elevator.sh" stop
    fi
    ;;
  *) usage; exit 1 ;;
esac
