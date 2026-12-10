#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
source /opt/louti/install/setup.bash
if [[ -r /opt/louti_elevator/install/setup.bash ]]; then
  source /opt/louti_elevator/install/setup.bash
fi
# Python/display changes are read from this independent checkout without C++ builds.
export PYTHONPATH="/project-code:/project-code/src/louti_bringup:/project-code/visualization:/project-code/vendor/farm_noetic${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$@"
