#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'EOF'
Usage: bash scripts/setup.sh [--no-build]

Creates this project's ignored runtime directories and builds louti:humble.
Requires an existing Docker installation; it does not install or change host ROS,
Docker, networking, services, farm containers or shell startup files.

Before starting real sensors, import actual hardware data (read-only source):
  python3 scripts/import_hardware.py \
    --body-from-lidar ~/.config/go2/body_from_lidar.json \
    --livox-config /absolute/path/to/installed/MID360s.json \
    --network-interface eth0
EOF
  exit 0
fi
[[ $# -le 1 && ( $# -eq 0 || "$1" == --no-build ) ]] || {
  printf '%s\n' 'Unknown setup argument. Run bash scripts/setup.sh --help.' >&2; exit 2;
}
python3 - "$repo_root" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]).resolve()
for name in ('config', 'config/local', 'runtime', 'runtime/home', 'runtime/ros',
             'runtime/tmp', 'runtime/maps', 'runtime/routes', 'runtime/logs',
             'runtime/logs/ros', 'runtime/fastlio_logs', 'runtime/pcd'):
    path = root / name
    if path.is_symlink():
        raise SystemExit('Refusing symlink in indoor configuration/runtime: ' + name)
    try:
        path.resolve().relative_to(root)
    except ValueError:
        raise SystemExit('Indoor runtime path escapes this repository: ' + name)
PY
mkdir -p "$repo_root/config/local" "$repo_root/runtime/"{home,ros,tmp,maps,routes,logs/ros,fastlio_logs,pcd}
if [[ ! -f "$repo_root/config/local/robot.yaml" ]]; then
  printf '%s\n' 'Hardware config is absent. Build can proceed; start remains blocked until hardware import.'
  printf '%s\n' 'Run python3 scripts/import_hardware.py --help for the calibration and driver config import.'
fi
if [[ "${1:-}" != --no-build ]]; then
  exec "$repo_root/scripts/louti" build
fi
