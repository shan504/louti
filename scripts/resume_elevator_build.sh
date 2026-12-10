#!/usr/bin/env bash
# Resume only an identified failed Elevator-LIO compiler container, never a runtime.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ $# == 1 && "$1" =~ ^[0-9a-f]{12,64}$ ]] \
  || die 'Usage: bash scripts/resume_elevator_build.sh FAILED_BUILD_CONTAINER_ID'
checkpoint=$1
docker info >/dev/null 2>&1 || die 'Docker access unavailable. Use the project wrapper and sudo -v.'
if ! metadata="$(docker inspect "$checkpoint" 2>/dev/null)"; then
  die 'Failed build container no longer exists. Run LOUTI_BUILD_JOBS=1 bash scripts/elevator.sh build; previous object files cannot be recovered.'
fi
full_id="$(/usr/bin/python3 -c '
import json,re,sys
rows=json.load(sys.stdin)
if len(rows)!=1:
    raise SystemExit("Expected exactly one failed compiler container")
c=rows[0]
cfg=c.get("Config",{})
state=c.get("State",{})
cmd=cfg.get("Cmd") or []
command=" ".join(cmd) if isinstance(cmd,list) else ""
if state.get("Status")!="exited" or state.get("Running") or state.get("ExitCode",0)==0:
    raise SystemExit("Checkpoint must be an exited failed build; no running container will be changed")
if cfg.get("WorkingDir")!="/opt/louti_elevator" or not all(s in command for s in (
    "colcon build", "--packages-select lio", "/opt/louti/install/setup.bash")):
    raise SystemExit("This container is not the failed Elevator-LIO build")
if c.get("Mounts"):
    raise SystemExit("Build checkpoint has external mounts; their contents are not included in docker commit")
cid=c.get("Id","")
if not re.fullmatch("[0-9a-f]{64}",cid):
    raise SystemExit("Invalid Docker container identity")
print(cid)
' <<< "$metadata")"
cache="louti:elevator-cache-${full_id:0:12}"
printf 'Retaining stopped build %s and its object files; single-job continuation.\n' "${full_id:0:12}"
docker commit "$full_id" "$cache"
docker build --network none --build-arg "LOUTI_ELEVATOR_CACHE=$cache" \
  -t louti:elevator -f "$root/docker/Dockerfile.elevator-resume" "$root"
printf '%s\n' 'Elevator-LIO image completed. Next: bash scripts/elevator.sh start'
