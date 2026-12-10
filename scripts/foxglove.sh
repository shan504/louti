#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
base_image="${LOUTI_IMAGE:-louti:humble}"
image="louti:foxglove"
container="louti-foxglove"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
usage() {
  cat <<'EOF'
Usage: bash scripts/foxglove.sh [start|stop|logs]
Default: start. Connect Foxglove to ws://GO2_IP:8766.
First start adds foxglove_bridge to ${LOUTI_IMAGE:-louti:humble}; later starts reuse louti:foxglove.
Only /louti/* topics and the connection graph are exposed. No client publishing,
parameter mutation or service-call capability is enabled.
This command never starts/stops louti-indoor or the farm containers.
EOF
}
owned_container() {
  local owner component
  owner="$(docker inspect -f '{{index .Config.Labels "io.louti.project"}}' "$container" 2>/dev/null)"
  component="$(docker inspect -f '{{index .Config.Labels "io.louti.component"}}' "$container" 2>/dev/null)"
  [[ "$owner" == shan504/louti && "$component" == foxglove ]] \
    || die "$container is absent or does not belong to this indoor Foxglove component."
}
show_endpoint() {
  printf '%s\n' 'Foxglove endpoint: ws://GO2_IP:8766. Check bridge logs for successful startup.'
  printf '%s\n' 'Point cloud: /louti/lio/cloud_registered; path: /louti/lio/path; fixed frame: louti_world.'
  printf '%s\n' 'View logs with: bash scripts/foxglove.sh logs'
}

command="${1:-start}"
[[ $# -le 1 ]] || die 'Expected at most one command.'
case "$command" in
  help|-h|--help) usage; exit 0 ;;
  start|stop|logs) ;;
  *) usage >&2; die "Unknown command: $command" ;;
esac
command -v docker >/dev/null 2>&1 || die 'Docker is unavailable on PATH.'
docker info >/dev/null 2>&1 || die 'Docker daemon unavailable or access denied.'

case "$command" in
  start)
    if docker inspect "$container" >/dev/null 2>&1; then
      owned_container
      if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
        docker start "$container" >/dev/null
      fi
      show_endpoint
      exit 0
    fi
    [[ -d "$repo_root/config" && ! -L "$repo_root/config" ]] \
      || die 'Expected this repository’s real config directory.'
    if ! docker image inspect "$image" >/dev/null 2>&1; then
      docker image inspect "$base_image" >/dev/null 2>&1 \
        || die "Base image $base_image is absent. Set LOUTI_IMAGE to the existing indoor image."
      proxy_args=()
      for name in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; do
        if [[ -n "${!name:-}" ]]; then
          # Pass values explicitly: the project-local sudo Docker wrapper does
          # not preserve the caller environment. Never persist them as ENV.
          proxy_args+=(--build-arg "$name=${!name}")
        fi
      done
      docker build --network host \
        --build-arg "LOUTI_BASE_IMAGE=$base_image" "${proxy_args[@]}" \
        -t "$image" -f "$repo_root/docker/Dockerfile.foxglove" "$repo_root"
    fi
    dds_args=()
    if [[ -s "$repo_root/config/local/cyclonedds.xml" ]]; then
      dds_args=(-e CYCLONEDDS_URI=file:///project-config/local/cyclonedds.xml)
    fi
    docker run -d --name "$container" \
      --label io.louti.project=shan504/louti --label io.louti.component=foxglove \
      --init --network host --ipc host --cap-drop=ALL --security-opt=no-new-privileges \
      --user "$(id -u):$(id -g)" --stop-signal SIGINT \
      --log-opt max-size=10m --log-opt max-file=2 \
      -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
      -e HOME=/tmp/louti-foxglove-home -e ROS_HOME=/tmp/louti-foxglove-ros \
      -e ROS_LOG_DIR=/tmp/louti-foxglove-ros/log "${dds_args[@]}" \
      --mount "type=bind,src=$repo_root/config,dst=/project-config,readonly" \
      "$image" bash -eo pipefail -c '
        unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy ALL_PROXY all_proxy
        mkdir -p "$HOME" "$ROS_HOME" "$ROS_LOG_DIR"
        exec ros2 launch foxglove_bridge foxglove_bridge_launch.xml \
          port:=8766 address:=0.0.0.0 \
          "capabilities:=[connectionGraph]" "topic_whitelist:=[/louti/.*]"
      '
    show_endpoint
    ;;
  stop)
    owned_container
    if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
      docker stop --time 10 "$container"
    fi
    # Preserve the stopped, labeled container for the next start.
    ;;
  logs)
    owned_container
    exec docker logs --follow --tail 80 "$container"
    ;;
esac
