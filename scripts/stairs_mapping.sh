#!/usr/bin/env bash
# Independent indoor fork of the installed, proven Go2 + MID360S LIO-SAM chain.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ $# == 0 ]] || { echo 'Usage: bash scripts/stairs_mapping.sh' >&2; exit 2; }
if [[ ${LOUTI_STAIRS_CLEAN:-} != 1 ]]; then
  exec env -i HOME="$HOME" USER="${USER:-$(id -un)}" TERM="${TERM:-xterm}" LANG=C.UTF-8 \
    PATH="$PATH" LOUTI_STAIRS_CLEAN=1 \
    GO2_BODY_FROM_LIDAR="${GO2_BODY_FROM_LIDAR:-}" GO2_DDS_FILE="${GO2_DDS_FILE:-}" \
    /bin/bash "$root/scripts/stairs_mapping.sh"
fi
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
base="$root/runtime/stairs"
mkdir -p "$base/ros/log" "$base/tmp"
export ROS_HOME="$base/ros" ROS_LOG_DIR="$base/ros/log" TMPDIR="$base/tmp"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for setup in /opt/ros/noetic/setup.bash "$HOME/mid360s_nk_noetic_ws/devel/setup.bash" "$HOME/mid360s_imu_noetic_ws/devel/setup.bash"; do
  [[ -r "$setup" ]] || die "Missing proven host setup: $setup"
  source "$setup" --extend
done
export ROS_MASTER_URI=http://127.0.0.1:11331 ROS_IP=127.0.0.1
unset ROS_HOSTNAME
exec 9>"$base/session.lock"
flock -n 9 || die 'An indoor stairs mapping session already owns this lock.'
docker info >/dev/null 2>&1 || die 'Docker access is required for the read-only Go2 DDS reader.'
docker image inspect go2-3d:edu >/dev/null 2>&1 || die 'Existing go2-3d:edu image is absent.'
if pgrep -af '(^|/)livox_ros_driver2_node([[:space:]]|$)'; then
  die 'A Livox driver is already running. Stop its own session before starting indoor mapping.'
fi
if command -v ss >/dev/null 2>&1; then
  for port in 56101 56201 56301 56401 56501; do
    [[ -z "$(ss -H -lun "sport = :$port")" ]] || die "LiDAR UDP port $port is in use; no existing process was stopped."
  done
else
  die 'ss is required to verify the physical LiDAR ports are free.'
fi
/usr/bin/python3 - <<'PY'
import socket
for port in (11331, 8766):
    with socket.socket() as probe:
        try: probe.bind(('0.0.0.0', port))
        except OSError: raise SystemExit(f'Port {port} is occupied. Stop its owning session explicitly; no bridge/master will be reused.')
PY
vendor="$root/vendor/farm_noetic"
for file in native_odom.py native_lio_seed.py go2_lio_nodes.launch dense_map.py; do
  [[ -r "$vendor/$file" ]] || die "Missing indoor vendored core: $file"
done
[[ -r "$root/scripts/stairs_display.py" ]] || die 'Missing indoor ROS1 display script.'
/usr/bin/python3 "$root/scripts/import_proven_mapping.py"
export GO2_BODY_FROM_LIDAR="$root/config/local/proven_body_from_lidar.json"
export GO2_DDS_FILE="$root/config/local/proven_cyclonedds.xml"
run="$(mktemp -d "$base/run_$(date +%Y%m%d_%H%M%S)_XXXX")"
mkdir -p "$run/dense" "$run/ros/log" "$run/tmp"
export LOUTI_STAIRS_RUN="$run" ROS_HOME="$run/ros" ROS_LOG_DIR="$run/ros/log" TMPDIR="$run/tmp"
cd -- "$run"
printf 'Indoor stairs archive: %s\nROS master: 11331; Foxglove: 8766; remote-control mapping only.\n' "$run"
pids=() names=()
start() {
  local name=$1; shift
  if [[ "$name" == native ]]; then
    # A distinct process group within the same terminal session preserves the
    # operator's existing sudo timestamp used by their Docker PATH wrapper.
    set -m
    "$@" >"$run/$name.log" 2>&1 &
    child=$!
    set +m
  else
    setsid "$@" >"$run/$name.log" 2>&1 &
    child=$!
  fi
  pids+=("$child"); names+=("$name")
}
cleanup() {
  local code=$? pid step active
  trap - EXIT INT TERM HUP
  for pid in "${pids[@]}"; do [[ "$pid" == "${master_pid:-}" ]] || kill -INT -- "-$pid" 2>/dev/null || true; done
  for step in {1..20}; do
    active=0
    for pid in "${pids[@]}"; do [[ "$pid" == "${master_pid:-}" ]] || ! kill -0 -- "-$pid" 2>/dev/null || active=1; done
    (( active )) || break
    sleep .25
  done
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep .2
  for pid in "${pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  printf 'Stopped only this indoor session. Archive retained: %s\n' "$run"
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
alive() {
  local i
  for i in "${!pids[@]}"; do
    if ! kill -0 "${pids[i]}" 2>/dev/null; then
      tail -n 20 "$run/${names[i]}.log" >&2
      if [[ "${names[i]}" == display || "${names[i]}" == bridge ]]; then
        printf '%s exited; mapping continues.\n' "${names[i]}" >&2
        unset 'pids[i]' 'names[i]'
      else
        die "${names[i]} exited; ending this indoor session."
      fi
    fi
  done
}
start master roscore -p 11331
master_pid=${pids[0]}
master_ready=false
for attempt in {1..10}; do
  if timeout 1s rosparam list >/dev/null 2>&1; then master_ready=true; break; fi
  alive
  sleep .2
done
[[ "$master_ready" == true ]] || die "Indoor ROS master did not become ready; logs: $run/master.log"
rosparam load "$root/config/local/proven_mapping.yaml"
/usr/bin/python3 - <<'PY'
import math
import rospy
for name in ('z_tollerance', 'rotation_tollerance'):
    key='/lio_sam/'+name
    previous=rospy.get_param(key, None)
    value=float(previous) if previous is not None else 0.
    if not math.isfinite(value): raise SystemExit('Invalid installed constraint: '+key)
    chosen=max(value, 1000.)
    rospy.set_param(key, chosen)
    print(f'Indoor 3D constraint {key}: installed={previous!r}, indoor={chosen} (no flat-floor clipping)')
for name,value in {'pointCloudTopic':'/livox/lidar', 'imuTopic':'/mid360s/imu_filtered',
    'imuType':1, 'imuRPYWeight':0., 'useImuHeadingInitialization':True,
    'extrinsicRPY':[1.,0.,0.,0.,1.,0.,0.,0.,1.],
    'savePCD':False, 'odomTopic':'/go2_lio/unused_projection_odom', 'loopClosureEnableFlag':True}.items():
    rospy.set_param('/lio_sam/'+name,value)
PY
cat >"$run/imu_units.py" <<'PY'
import rospy
from sensor_msgs.msg import Imu
rospy.init_node('louti_mid360s_imu_units')
pub=rospy.Publisher('/mid360s/imu_si',Imu,queue_size=200)
def receive(msg):
    msg.linear_acceleration.x*=9.8035
    msg.linear_acceleration.y*=9.8035
    msg.linear_acceleration.z*=9.8035
    if msg.linear_acceleration_covariance[0]>=0:
        msg.linear_acceleration_covariance=[v*9.8035**2 for v in msg.linear_acceleration_covariance]
    pub.publish(msg)
sub=rospy.Subscriber('/livox/imu',Imu,receive,queue_size=200,tcp_nodelay=True)
rospy.spin()
PY
start native /bin/bash "$root/scripts/indoor_native_odom.sh"
start native_seed /usr/bin/python3 -u "$vendor/native_lio_seed.py"
start imu_units /usr/bin/python3 -u "$run/imu_units.py"
start attitude rosrun imu_filter_madgwick imu_filter_node __name:=louti_mid360s_attitude \
  _use_mag:=false _world_frame:=enu _publish_tf:=false _remove_gravity_vector:=false \
  imu/data_raw:=/mid360s/imu_si imu/data:=/mid360s/imu_filtered
start lidar roslaunch -p 11331 "$root/config/local/proven_driver.launch"
start mapping roslaunch -p 11331 "$vendor/go2_lio_nodes.launch"
start dense nice -n 10 /usr/bin/python3 -u "$vendor/dense_map.py" \
  /go2_visual/dense_map:=/louti/visualization/dense_cloud \
  "_archive_dir:=$run/dense" _surveyed_corridor:=false \
  _voxel:=0.015 _fine_voxel:=0.0075 _max_points:=450000 _scan_period:=0.09 _period:=3.5
start display /usr/bin/python3 -u "$root/scripts/stairs_display.py"
start bridge roslaunch -p 11331 foxglove_bridge foxglove_bridge.launch port:=8766 \
  'topic_whitelist:=["^/(tf|tf_static|louti/.*|go2_visual/dense_map|go2_visual/live/model_mesh|lio_sam/mapping/path)$"]' \
  'capabilities:=[connectionGraph]'
wait_topic() {
  local topic=$1 limit=$2 deadline=$((SECONDS+$2))
  printf 'Waiting for %s (at most %ss) ...\n' "$topic" "$limit"
  until timeout 5s rostopic echo -n 1 "$topic" >/dev/null 2>&1; do
    alive
    if (( SECONDS >= deadline )); then
      for name in native native_seed lidar imu_units attitude mapping dense; do
        printf '\n%s recent output:\n' "$name" >&2
        tail -n 8 "$run/$name.log" >&2
      done
      die "No data on $topic; ended this indoor session. Logs retained in $run"
    fi
  done
  alive
  printf 'Received %s\n' "$topic"
}
wait_topic /livox/lidar/point_num 20
wait_topic /mid360s/imu_filtered/header 20
wait_topic /go2_native/odometry/header 30
wait_topic /lio_sam/mapping/odometry/header 45
wait_topic /louti/visualization/dense_cloud/header 30
printf 'Live Go2 odometry, MID360S, LIO-SAM and full 3D dense cloud are publishing. Foxglove: ws://GO2_IP:8766.\n'
printf 'Use the existing Go2 remote. No motion commands are sent by this launcher. Ctrl+C stops this session only.\nLogs: %s\n' "$run"
while :; do sleep 1; alive; done
