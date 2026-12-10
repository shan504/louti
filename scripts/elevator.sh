#!/usr/bin/env bash
# Elevator-LIO uses this indoor project's driver, SCAN interfaces and Go2 gate.
set -Eeuo pipefail
trap 'rc=$?; printf "\n里程计运行命令失败：%s 第 %s 行，退出码 %s。\n" "${BASH_SOURCE[0]}" "$LINENO" "$rc" >&2' ERR
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
image=louti:elevator
container=louti-indoor
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
owned() {
  [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.project"}}' "$1")" == shan504/louti ]] \
    || die "$1 does not belong to this indoor project."
}
[[ $# -eq 1 ]] || die 'Usage: bash scripts/elevator.sh build|start|view|stop|logs|check|shell'
docker info >/dev/null 2>&1 || die 'Docker access denied; use the project Docker wrapper and sudo -v.'
case "$1" in
  build)
    docker image inspect louti:humble >/dev/null 2>&1 || die 'Existing louti:humble base image is required.'
    jobs="${LOUTI_BUILD_JOBS:-1}"
    [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die 'LOUTI_BUILD_JOBS must be a positive integer.'
    args=()
    for key in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; do
      [[ -z "${!key:-}" ]] || args+=(--build-arg "$key=${!key}")
    done
    docker build --network host "${args[@]}" --build-arg "BUILD_JOBS=$jobs" \
      -t "$image" -f "$root/docker/Dockerfile.elevator" "$root"
    ;;
  start)
    runtime_profile="${LOUTI_RUNTIME_PROFILE:-mapping}"
    [[ "$runtime_profile" == mapping || "$runtime_profile" == replay ]] \
      || die 'LOUTI_RUNTIME_PROFILE must be mapping or replay.'
    mkdir -p "$root/runtime/elevator"
    exec 9>"$root/runtime/elevator/start.lock"
    flock -n 9 || die 'Another indoor start is in progress.'
    if docker inspect "$container" >/dev/null 2>&1; then
      owned "$container"
      [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]] || die 'Indoor mapping is already running. Stop its session before changing backend.'
      docker rm "$container" >/dev/null
    fi
    docker image inspect "$image" >/dev/null 2>&1 || die 'Run bash scripts/elevator.sh build once first.'
    names="$(docker ps --format '{{.Names}}')"
    if printf '%s\n' "$names" | grep -Eq '^(go2-lio-nav|go2-nav|go2-3d-nav)$'; then
      die 'A farm navigation container is running. Stop its own session normally first.'
    fi
    command -v ss >/dev/null || die 'ss is needed to check the physical LiDAR receive ports.'
    sockets="$(ss -H -u -a -n '( sport = :56101 or sport = :56201 or sport = :56301 or sport = :56401 or sport = :56501 )')"
    [[ -z "$sockets" ]] || die 'MID360S receive ports are occupied. No existing driver was stopped.'
    /usr/bin/python3 "$root/scripts/prepare_elevator.py" --profile "$runtime_profile"
    bash "$root/scripts/setup.sh" --no-build
    # This Go2's proven wired MID360S path needs a secondary host address and
    # a sensor-only route. Never replace eth0's Go2 address or the Wi-Fi route.
    /usr/bin/python3 "$root/scripts/lidar_network.py" \
      "$root/config/local/elevator/livox.json" --interface eth0 --configure
    run="$(mktemp -d "$root/runtime/elevator/run_$(date +%Y%m%d_%H%M%S)_XXXX")"
    mkdir -p "$run/pcd" "$run/logs" "$root/runtime/elevator_sdk"
    cp -a "$root/config/local/elevator" "$run/config"
    args=()
    if [[ -s "$root/config/local/cyclonedds.xml" ]]; then
      args=(-e CYCLONEDDS_URI=file:///project-config/local/cyclonedds.xml)
    fi
    docker run -d --name "$container" --label io.louti.project=shan504/louti \
      --label io.louti.backend=elevator --label "io.louti.run=$run" \
      --label "io.louti.profile=$runtime_profile" \
      --init --network host --ipc host --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" --stop-signal SIGINT \
      --log-opt max-size=20m --log-opt max-file=3 \
      -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
      -e HOME=/runtime/home -e ROS_HOME=/runtime/ros -e ROS_LOG_DIR=/runtime/logs/ros "${args[@]}" \
      --mount "type=bind,src=$root/config,dst=/project-config,readonly" \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$root/runtime,dst=/runtime" \
      --mount "type=bind,src=$run/config,dst=/opt/louti_elevator/install/lio/share/lio/yaml,readonly" \
      --mount "type=bind,src=$run/pcd,dst=/opt/louti_elevator/src/lio/PCD" \
      --mount "type=bind,src=$run/logs,dst=/opt/louti_elevator/src/lio/temp" \
      --mount "type=bind,src=$root/docker/elevator-entrypoint.sh,dst=/usr/local/bin/louti-entrypoint,readonly" \
      --entrypoint /bin/bash "$image" /usr/local/bin/louti-entrypoint \
      ros2 launch /project-code/src/louti_bringup/launch/elevator.launch.py "runtime_profile:=$runtime_profile"
    if [[ "$runtime_profile" == replay ]]; then
      printf 'Elevator-LIO replay started DISARMED: 10 Hz, no PCD/map recording. Session: %s\n' "$run"
    else
      printf 'Elevator-LIO started DISARMED. Map archive: %s\n' "$run"
    fi
    printf '%s\n' 'Keep Go2 stationary during IMU initialization; use scripts/elevator.sh logs.'
    ;;
  view)
    owned "$container"
    [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.backend"}}' "$container")" == elevator ]] || die 'Start the Elevator-LIO runtime first.'
    [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]] || die 'The Elevator-LIO runtime has stopped. Read its logs first.'
    docker image inspect louti:foxglove >/dev/null 2>&1 || die 'Existing indoor louti:foxglove image is required.'
    mkdir -p "$root/runtime/elevator/display"
    if docker inspect louti-foxglove >/dev/null 2>&1; then
      owned louti-foxglove
      [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.component"}}' louti-foxglove)" == foxglove ]] || die 'Unexpected component owns louti-foxglove.'
      docker stop --time 10 louti-foxglove >/dev/null
      docker rm louti-foxglove >/dev/null
    fi
    /usr/bin/python3 - <<'PY'
import socket
with socket.socket() as s:
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try: s.bind(('0.0.0.0', 8766))
    except OSError: raise SystemExit('Foxglove port 8766 is occupied by another process; nothing was stopped.')
PY
    args=()
    if [[ -s "$root/config/local/cyclonedds.xml" ]]; then
      args=(-e CYCLONEDDS_URI=file:///project-config/local/cyclonedds.xml)
    fi
    docker run -d --name louti-foxglove --label io.louti.project=shan504/louti \
      --label io.louti.component=foxglove --label io.louti.display-version=elevator \
      --init --network host --ipc host --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" --stop-signal SIGINT \
      --log-opt max-size=10m --log-opt max-file=2 \
      -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
      -e HOME=/tmp/louti-display -e ROS_HOME=/tmp/louti-display/ros -e ROS_LOG_DIR=/tmp/louti-display/log \
      "${args[@]}" --mount "type=bind,src=$root/config,dst=/project-config,readonly" \
      --mount "type=bind,src=$root,dst=/project-code,readonly" \
      --mount "type=bind,src=$root/runtime/elevator/display,dst=/display-state" \
      --entrypoint /bin/bash louti:foxglove /project-code/docker/elevator-entrypoint.sh \
      bash /project-code/visualization/elevator_run.sh
    printf '%s\n' 'Foxglove: ws://192.168.1.230:8766 | existing Go2 panel | display/fixed frame: louti_ground; follow: off | /louti/visualization/dense_cloud + go2_model'
    ;;
  stop)
    if ! docker inspect "$container" >/dev/null 2>&1; then
      printf '%s\n' '旧室内里程计容器已不存在，无需重复停止。'
      exit 0
    fi
    owned "$container"
    if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
      bash "$root/scripts/louti" disarm || true
      docker stop --time 60 "$container"
      if [[ "$(docker inspect -f '{{.State.ExitCode}}' "$container")" == 137 ]]; then
        printf '%s\n' 'Shutdown exceeded 60 seconds; final merged PCD may be incomplete. Per-frame files are retained.' >&2
      fi
    else
      printf '旧室内里程计已退出（退出码 %s），正在清理。\n' "$(docker inspect -f '{{.State.ExitCode}}' "$container")"
    fi
    bash "$root/scripts/louti" stop
    ;;
  logs|check|shell)
    exec bash "$root/scripts/louti" "$1"
    ;;
  *) die 'Usage: bash scripts/elevator.sh build|start|view|stop|logs|check|shell' ;;
esac
