#!/usr/bin/env bash
# Read Go2 DDS using the installed image; publish only into the indoor ROS1 master.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
vendor="$root/vendor/farm_noetic"
: "${LOUTI_STAIRS_RUN:?Start through stairs_mapping.sh}"
[[ "${ROS_MASTER_URI:-}" == http://127.0.0.1:11331 ]] || { echo 'Indoor ROS master must be 11331' >&2; exit 1; }
work="$LOUTI_STAIRS_RUN/native"
mkdir -p "$work/ros/log" "$work/ros/tmp"
mkfifo "$work/odom"
touch "$work/running"
export LOUTI_NATIVE_LEASE="$work/running" LOUTI_NATIVE_STATUS=0
docker image inspect go2-3d:edu >/dev/null
container="louti-native-$(basename "$LOUTI_STAIRS_RUN")"
finish() {
  trap - EXIT INT TERM
  rm -f -- "$work/running"
  if [[ -s "$work/id" ]]; then
    read -r cid < "$work/id" || true
    if [[ "$cid" =~ ^[0-9a-f]{64}$ ]] && \
       [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.project"}}' "$cid" 2>/dev/null)" == shan504/louti ]] && \
       [[ "$(docker inspect -f '{{index .Config.Labels "io.louti.component"}}' "$cid" 2>/dev/null)" == stairs-native ]]; then
      docker stop --time 5 "$cid" >/dev/null 2>&1 || true
    fi
  fi
  [[ -z "${reader_pid:-}" ]] || kill -INT "$reader_pid" 2>/dev/null || true
  [[ -z "${dds_pid:-}" ]] || wait "$dds_pid" 2>/dev/null || true
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
docker run --rm --init --network host --read-only --tmpfs /tmp:rw,nosuid,nodev \
  --name "$container" --cidfile "$work/id" \
  --label io.louti.project=shan504/louti --label io.louti.component=stairs-native \
  --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
  -e ROS_DOMAIN_ID=0 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_LOCALHOST_ONLY=0 \
  -e CYCLONEDDS_URI=file:///etc/cyclonedds.xml \
  -e HOME=/run/louti_native_ros -e ROS_HOME=/run/louti_native_ros -e ROS_LOG_DIR=/run/louti_native_ros/log \
  -e TMPDIR=/run/louti_native_ros/tmp -e LOUTI_NATIVE_LEASE=/run/go2_native/running -e LOUTI_NATIVE_STATUS=0 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,src=$work,dst=/run/go2_native,readonly" \
  --mount "type=bind,src=$work/ros,dst=/run/louti_native_ros" \
  --mount "type=bind,src=$root/config/local/proven_cyclonedds.xml,dst=/etc/cyclonedds.xml,readonly" \
  --mount "type=bind,src=$vendor,dst=/opt/louti-native,readonly" \
  --entrypoint /bin/bash go2-3d:edu -c \
  'set -e; source /opt/ros/humble/setup.bash; source /ros2_ws/install/setup.bash; mkdir -p "$ROS_HOME" "$ROS_LOG_DIR"; exec /usr/bin/python3 -u /opt/louti-native/native_odom.py dds' >"$work/odom" &
dds_pid=$!
/usr/bin/python3 -u "$vendor/native_odom.py" pipe <"$work/odom" &
reader_pid=$!
wait -n "$dds_pid" "$reader_pid"
