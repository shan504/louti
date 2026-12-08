#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
failures=0
printf 'Project: %s\nArchitecture: %s\n' "$repo_root" "$(uname -m)"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    printf '%s\n' 'Docker daemon: accessible'
  else
    printf '%s\n' 'FAIL: Docker daemon is unavailable or this user lacks access.'
    failures=$((failures + 1))
  fi
else
  printf '%s\n' 'FAIL: Docker is not installed. No host installation was attempted.'
  failures=$((failures + 1))
fi
for file in robot.yaml body_from_lidar.json livox.json; do
  if [[ -s "$repo_root/config/local/$file" ]]; then
    printf 'Hardware file: %s present\n' "$file"
  else
    printf 'FAIL: config/local/%s is missing. Run import_hardware.py.\n' "$file"
    failures=$((failures + 1))
  fi
done
if command -v ss >/dev/null 2>&1; then
  if udp_sockets="$(ss -H -u -a -n '( sport = :56101 or sport = :56201 or sport = :56301 or sport = :56401 or sport = :56501 )' 2>/dev/null)"; then
    if [[ -n "$udp_sockets" ]]; then
      printf '%s\n' 'MID360s UDP receiver ports are occupied (expected only if the indoor driver itself is already running):' "$udp_sockets"
      printf '%s\n' 'Do not start another LiDAR driver. Doctor does not stop processes.'
      # No PID claim: a listener cannot be attributed to a project from its port alone.
    else
      printf '%s\n' 'MID360s UDP receive ports 56101–56501: no current bindings detected'
    fi
  else
    printf '%s\n' 'UNVERIFIED: ss could not inspect UDP sockets. Driver bind failures remain fatal.'
  fi
else
  printf '%s\n' 'UNVERIFIED: ss is absent; LiDAR port conflicts could not be checked. No host package was installed.'
fi
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  if ! docker image inspect "${LOUTI_IMAGE:-louti:humble}" >/dev/null 2>&1; then
    printf '%s\n' 'FAIL: indoor image is absent; run scripts/louti build.'
    failures=$((failures + 1))
  fi
  printf '%s\n' 'Running containers (read-only check):'
  docker ps --format '{{.Names}}  {{.Image}}'
  if docker ps --format '{{.Names}}' | grep -Eq '^(go2-lio-nav|go2-nav|go2-3d-nav)$'; then
    printf '%s\n' 'FAIL: a known farm navigation container is running; stop it with its own normal shutdown before indoor motion.'
    failures=$((failures + 1))
  fi
fi
printf '%s\n' 'Doctor does not establish real sensor rates, stair traversability, calibration accuracy or robot readiness.'
printf '%s\n' 'Live gate checks must pass after start; all motion starts disarmed.'
(( failures == 0 ))
